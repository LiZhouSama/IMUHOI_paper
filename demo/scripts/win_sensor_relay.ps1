<#
.SYNOPSIS
    Zero-dependency Windows PowerShell + inline .NET (C#) hardware relay for IMUHOI Capture Studio.

.DESCRIPTION
    Captures local Xsens MVN UDP packets (0.0.0.0:$UdpPort) AND TB100 USB-Serial bytes ($ComPort),
    timestamps every datagram/chunk immediately using Windows QPC (Stopwatch.GetTimestamp() -> ns),
    and streams framed IMHR binary packets outbound over TCP (NoDelay=true) to WSL 127.0.0.1:17900.
    Requires ZERO Windows Python installations and avoids WSL2 NAT inbound firewall issues.

.EXAMPLE
    .\demo\scripts\win_sensor_relay.ps1
    .\demo\scripts\win_sensor_relay.ps1 -ComPort COM4 -Baud 115200 -UdpPort 9763
    .\demo\scripts\win_sensor_relay.ps1 -DisableSerial
#>

[CmdletBinding()]
param(
    [string]$ComPort = "AUTO",
    [int]$Baud = 115200,
    [int]$UdpPort = 9763,
    [string]$WslHost = "127.0.0.1",
    [int]$WslPort = 17900,
    [switch]$DisableSerial,
    [switch]$DisableUdp,
    [switch]$ExitOnServerShutdown
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Resolve-CandidateComPorts {
    param([string]$Requested)
    if ($Requested -and $Requested.ToUpperInvariant() -ne "AUTO") {
        return @($Requested.Trim().ToUpperInvariant())
    }

    $candidates = @()
    $incomingBtPorts = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
    try {
        $pnp = @(Get-CimInstance -ClassName Win32_PnPEntity -ErrorAction Stop |
            Where-Object { $_.Name -and $_.Name -match '\(COM(\d+)\)' })
        foreach ($dev in $pnp) {
            if ($dev.Name -match '\((COM\d+)\)') {
                $portName = $Matches[1].ToUpperInvariant()
                $desc = [string]$dev.Name
                $pnpId = ""
                try {
                    if ($null -ne $dev.PNPDeviceID) { $pnpId = [string]$dev.PNPDeviceID }
                } catch {}

                if ($desc -match 'Xsens|Awinda' -or $pnpId -match 'VID_2639') {
                    Write-Host ("[Relay] Skipping Xsens Awinda COM port {0} ({1})" -f $portName, $desc) -ForegroundColor DarkGray
                    continue
                }
                if ($pnpId -match 'VID&0001004C') {
                    Write-Host ("[Relay] Skipping Apple Bluetooth COM port {0} ({1})" -f $portName, $pnpId) -ForegroundColor DarkGray
                    continue
                }

                $isBt = ($desc -match 'Bluetooth') -or ($pnpId -match '^BTHENUM\\')
                if ($isBt) {
                    # Windows Bluetooth SPP creates an Incoming port with all-zero MAC (000000000000)
                    # and an Outgoing port with the remote HC-05 MAC (e.g. LOCALMFG&0046). Skip Incoming!
                    if ($pnpId -match '000000000000') {
                        [void]$incomingBtPorts.Add($portName)
                        Write-Host ("[Relay] Skipping Bluetooth Incoming port {0} ({1})" -f $portName, $pnpId) -ForegroundColor DarkGray
                        continue
                    }
                }

                $score = 0
                if ($desc -match 'CH340|CP210|FTDI|Silicon Labs|USB Serial|USB-SERIAL|Prolific|UART') {
                    $score += 100
                } elseif ($isBt) {
                    # Outgoing Bluetooth SPP (e.g. HC-05 TB100)
                    $score += 60
                    if ($pnpId -match 'LOCALMFG&[0-9A-Fa-f]{4}' -and $pnpId -notmatch 'LOCALMFG&0000') {
                        $score += 20
                    }
                }
                if ($portName -eq 'COM1') {
                    $score -= 20
                }
                $portNum = 999
                if ($portName -match '^COM(\d+)$') { $portNum = [int]$Matches[1] }
                $candidates += [PSCustomObject]@{
                    Port    = $portName
                    Score   = $score
                    PortNum = $portNum
                    Name    = $desc
                }
            }
        }
    } catch {
        # Fall back to SerialPort.GetPortNames()
    }

    $ordered = @()
    $seen = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
    if ($candidates.Count -gt 0) {
        $sorted = @($candidates | Sort-Object -Property @{Expression='Score'; Descending=$true}, @{Expression='PortNum'; Ascending=$true})
        foreach ($item in $sorted) {
            if ($seen.Add($item.Port)) {
                $ordered += $item.Port
            }
        }
        Write-Host ("[Relay] Auto-detected serial candidates (priority order): {0}" -f ($ordered -join ", ")) -ForegroundColor Cyan
        return $ordered
    }

    $ports = @([System.IO.Ports.SerialPort]::GetPortNames() | Sort-Object)
    foreach ($p in $ports) {
        if (-not $incomingBtPorts.Contains($p) -and $seen.Add($p)) {
            $ordered += $p.ToUpperInvariant()
        }
    }
    if ($ordered.Count -gt 0) {
        Write-Host ("[Relay] Auto-detected serial candidates: {0}" -f ($ordered -join ", ")) -ForegroundColor Cyan
    }
    return $ordered
}

$csharpSource = @"
using System;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.IO;
using System.IO.Ports;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;

namespace ImuhoiRelay
{
    public sealed class WinSensorRelay : IDisposable
    {
        private const byte STREAM_XSENS_UDP = 1;
        private const byte STREAM_TB100_RAW = 2;
        private const byte STREAM_HEARTBEAT = 3;
        private const byte STREAM_SHUTDOWN = 4;

        private readonly string[] _candidatePorts;
        private readonly bool _autoComPort;
        private readonly int _baud;
        private readonly int _udpPort;
        private readonly string _wslHost;
        private readonly int _wslPort;
        private readonly bool _enableSerial;
        private readonly bool _enableUdp;
        private readonly bool _exitOnServerShutdown;

        private readonly CancellationTokenSource _cts = new CancellationTokenSource();
        private readonly BlockingCollection<byte[]> _sendQueue = new BlockingCollection<byte[]>(2048);

        private int _seq = 0;
        private volatile bool _tcpConnected = false;
        private volatile bool _udpBound = false;
        private volatile bool _serialOpen = false;
        private volatile string _activeComPort = "";
        private volatile string _udpError = "";
        private volatile string _serialError = "";

        private long _udpPacketsTotal = 0;
        private long _serialBytesTotal = 0;
        private long _serialChunksTotal = 0;
        private long _droppedFramesTotal = 0;

        private Thread _tcpThread;
        private Thread _udpThread;
        private Thread _serialThread;
        private Thread _telemetryThread;

        public WinSensorRelay(
            string[] candidatePorts,
            bool autoComPort,
            int baud,
            int udpPort,
            string wslHost,
            int wslPort,
            bool enableSerial,
            bool enableUdp,
            bool exitOnServerShutdown)
        {
            _candidatePorts = candidatePorts ?? new string[0];
            _autoComPort = autoComPort;
            _baud = baud;
            _udpPort = udpPort;
            _wslHost = wslHost;
            _wslPort = wslPort;
            _enableSerial = enableSerial;
            _enableUdp = enableUdp;
            _exitOnServerShutdown = exitOnServerShutdown;
        }

        private static ulong GetQpcNanoseconds()
        {
            long ticks = Stopwatch.GetTimestamp();
            long freq = Stopwatch.Frequency;
            decimal ns = ((decimal)ticks * 1000000000m) / (decimal)freq;
            if (ns < 0m) return 0UL;
            return (ulong)ns;
        }

        private static void WriteUInt16BE(byte[] buf, int offset, ushort val)
        {
            buf[offset] = (byte)((val >> 8) & 0xFF);
            buf[offset + 1] = (byte)(val & 0xFF);
        }

        private static void WriteUInt32BE(byte[] buf, int offset, uint val)
        {
            buf[offset] = (byte)((val >> 24) & 0xFF);
            buf[offset + 1] = (byte)((val >> 16) & 0xFF);
            buf[offset + 2] = (byte)((val >> 8) & 0xFF);
            buf[offset + 3] = (byte)(val & 0xFF);
        }

        private static void WriteUInt64BE(byte[] buf, int offset, ulong val)
        {
            buf[offset] = (byte)((val >> 56) & 0xFF);
            buf[offset + 1] = (byte)((val >> 48) & 0xFF);
            buf[offset + 2] = (byte)((val >> 40) & 0xFF);
            buf[offset + 3] = (byte)((val >> 32) & 0xFF);
            buf[offset + 4] = (byte)((val >> 24) & 0xFF);
            buf[offset + 5] = (byte)((val >> 16) & 0xFF);
            buf[offset + 6] = (byte)((val >> 8) & 0xFF);
            buf[offset + 7] = (byte)(val & 0xFF);
        }

        private byte[] BuildFrame(byte streamId, byte flags, ulong qpcNs, byte[] payload, int count)
        {
            uint seq = unchecked((uint)Interlocked.Increment(ref _seq));
            byte[] frame = new byte[24 + count];
            frame[0] = (byte)'I';
            frame[1] = (byte)'M';
            frame[2] = (byte)'H';
            frame[3] = (byte)'R';
            frame[4] = streamId;
            frame[5] = flags;
            WriteUInt16BE(frame, 6, 0);
            WriteUInt64BE(frame, 8, qpcNs);
            WriteUInt32BE(frame, 16, seq);
            WriteUInt32BE(frame, 20, (uint)count);
            if (count > 0 && payload != null)
            {
                Buffer.BlockCopy(payload, 0, frame, 24, count);
            }
            return frame;
        }

        private void EnqueueFrame(byte streamId, byte flags, ulong qpcNs, byte[] payload, int count)
        {
            if (!_tcpConnected)
            {
                return;
            }
            byte[] frame = BuildFrame(streamId, flags, qpcNs, payload, count);
            if (!_sendQueue.TryAdd(frame))
            {
                byte[] ignored;
                _sendQueue.TryTake(out ignored);
                _sendQueue.TryAdd(frame);
                Interlocked.Increment(ref _droppedFramesTotal);
            }
        }

        public void Start()
        {
            _tcpThread = new Thread(TcpSenderLoop) { IsBackground = true, Name = "imhr-tcp" };
            _tcpThread.Start();

            if (_enableUdp)
            {
                _udpThread = new Thread(UdpReceiverLoop) { IsBackground = true, Name = "imhr-udp" };
                _udpThread.Start();
            }

            if (_enableSerial)
            {
                _serialThread = new Thread(SerialReceiverLoop) { IsBackground = true, Name = "imhr-serial" };
                _serialThread.Start();
            }

            _telemetryThread = new Thread(TelemetryLoop) { IsBackground = true, Name = "imhr-telemetry" };
            _telemetryThread.Start();
        }

        public void Stop()
        {
            if (!_cts.IsCancellationRequested)
            {
                _cts.Cancel();
            }
            try { _sendQueue.CompleteAdding(); } catch { }
        }

        public void WaitForExit()
        {
            WaitForExit(Timeout.Infinite);
        }

        public bool WaitForExit(int timeoutMs)
        {
            bool signaled = _cts.Token.WaitHandle.WaitOne(timeoutMs);
            if (!signaled)
            {
                return false;
            }
            JoinQuiet(_udpThread, 600);
            JoinQuiet(_serialThread, 600);
            JoinQuiet(_tcpThread, 600);
            JoinQuiet(_telemetryThread, 600);
            return true;
        }

        private static void JoinQuiet(Thread t, int timeoutMs)
        {
            if (t != null && t.IsAlive)
            {
                try { t.Join(timeoutMs); } catch { }
            }
        }

        private bool PollServerShutdown(NetworkStream stream, byte[] ctrlBuf, ref int ctrlLen, ref int skipPayload)
        {
            while (stream.DataAvailable)
            {
                if (skipPayload > 0)
                {
                    byte[] tmp = new byte[Math.Min(skipPayload, 256)];
                    int skipped = stream.Read(tmp, 0, tmp.Length);
                    if (skipped <= 0) break;
                    skipPayload -= skipped;
                    continue;
                }
                int got = stream.Read(ctrlBuf, ctrlLen, 24 - ctrlLen);
                if (got <= 0) break;
                ctrlLen += got;
                if (ctrlLen == 24)
                {
                    ctrlLen = 0;
                    if (ctrlBuf[0] == (byte)'I' && ctrlBuf[1] == (byte)'M' && ctrlBuf[2] == (byte)'H' && ctrlBuf[3] == (byte)'R')
                    {
                        byte sid = ctrlBuf[4];
                        uint pLen = ((uint)ctrlBuf[20] << 24) | ((uint)ctrlBuf[21] << 16) | ((uint)ctrlBuf[22] << 8) | (uint)ctrlBuf[23];
                        if (pLen > 0 && pLen <= 1048576U)
                        {
                            skipPayload = (int)pLen;
                        }
                        if (sid == STREAM_SHUTDOWN)
                        {
                            return true;
                        }
                    }
                }
            }
            return false;
        }

        private void TcpSenderLoop()
        {
            CancellationToken token = _cts.Token;
            while (!token.IsCancellationRequested)
            {
                TcpClient client = null;
                try
                {
                    client = new TcpClient();
                    client.NoDelay = true;
                    client.SendTimeout = 10000;
                    client.SendBufferSize = 65536;
                    client.Connect(_wslHost, _wslPort);
                    NetworkStream stream = client.GetStream();
                    // Drain any stale queued items before enabling live forwarding on the new connection.
                    byte[] stale;
                    while (_sendQueue.TryTake(out stale)) { }
                    _tcpConnected = true;
                    Console.WriteLine(string.Format("[Relay] Connected to WSL {0}:{1}", _wslHost, _wslPort));

                    byte[] ctrlBuf = new byte[24];
                    int ctrlLen = 0;
                    int skipPayload = 0;
                    MemoryStream batchBuf = new MemoryStream(16384);
                    const int maxBatchBytes = 16384;
                    bool isLoopback = string.Equals(_wslHost, "127.0.0.1", StringComparison.OrdinalIgnoreCase)
                        || string.Equals(_wslHost, "localhost", StringComparison.OrdinalIgnoreCase)
                        || string.Equals(_wslHost, "::1", StringComparison.OrdinalIgnoreCase);
                    int coalesceMs = isLoopback ? 0 : 10;

                    while (!token.IsCancellationRequested)
                    {
                        if (PollServerShutdown(stream, ctrlBuf, ref ctrlLen, ref skipPayload))
                        {
                            if (_exitOnServerShutdown)
                            {
                                Console.WriteLine("[Relay] Received shutdown signal from studio backend; releasing COM port and exiting.");
                                Stop();
                                return;
                            }
                            Console.WriteLine("[Relay] Studio backend requested shutdown; waiting for reconnect...");
                            break;
                        }

                        byte[] frame;
                        if (_sendQueue.TryTake(out frame, 150))
                        {
                            // Micro-batch queued IMHR frames (each already carries its exact QPC arrival stamp)
                            // into a single TCP write (~10 ms window) to avoid flooding Wi-Fi/SSH with 330+ tiny packets/s.
                            batchBuf.SetLength(0);
                            batchBuf.Write(frame, 0, frame.Length);
                            long batchStart = Stopwatch.GetTimestamp();
                            while (batchBuf.Length < maxBatchBytes)
                            {
                                byte[] extra;
                                if (_sendQueue.TryTake(out extra))
                                {
                                    batchBuf.Write(extra, 0, extra.Length);
                                    continue;
                                }
                                double elapsedMs = (Stopwatch.GetTimestamp() - batchStart) * 1000.0 / Stopwatch.Frequency;
                                int remainMs = coalesceMs - (int)elapsedMs;
                                if (remainMs <= 0)
                                {
                                    break;
                                }
                                if (_sendQueue.TryTake(out extra, Math.Min(remainMs, 4)))
                                {
                                    batchBuf.Write(extra, 0, extra.Length);
                                }
                                else
                                {
                                    break;
                                }
                            }
                            byte[] outBytes = batchBuf.GetBuffer();
                            stream.Write(outBytes, 0, (int)batchBuf.Length);
                        }
                        else if (client.Client.Poll(0, SelectMode.SelectRead) && client.Client.Available == 0)
                        {
                            // Server closed connection cleanly while idle.
                            throw new IOException("Remote closed TCP connection");
                        }
                    }
                }
                catch (OperationCanceledException)
                {
                    break;
                }
                catch (Exception ex)
                {
                    if (_tcpConnected)
                    {
                        Console.WriteLine(string.Format("[Relay] WSL TCP disconnected: {0}", ex.Message));
                    }
                }
                finally
                {
                    _tcpConnected = false;
                    if (client != null)
                    {
                        try { client.Close(); } catch { }
                    }
                }

                // Drain stale queued packets while disconnected
                byte[] discard;
                while (_sendQueue.TryTake(out discard)) { }

                if (!token.IsCancellationRequested)
                {
                    token.WaitHandle.WaitOne(1000);
                }
            }
        }

        private void UdpReceiverLoop()
        {
            CancellationToken token = _cts.Token;
            while (!token.IsCancellationRequested)
            {
                UdpClient udp = null;
                try
                {
                    udp = new UdpClient();
                    udp.Client.SetSocketOption(SocketOptionLevel.Socket, SocketOptionName.ReuseAddress, true);
                    udp.Client.ReceiveBufferSize = 4 * 1024 * 1024;
                    udp.Client.Bind(new IPEndPoint(IPAddress.Any, _udpPort));
                    udp.Client.ReceiveTimeout = 250;
                    _udpBound = true;
                    _udpError = "";
                    Console.WriteLine(string.Format("[Relay] Listening Xsens UDP on 0.0.0.0:{0}", _udpPort));

                    IPEndPoint remote = new IPEndPoint(IPAddress.Any, 0);
                    while (!token.IsCancellationRequested)
                    {
                        try
                        {
                            byte[] data = udp.Receive(ref remote);
                            ulong qpcNs = GetQpcNanoseconds();
                            if (data != null && data.Length > 0)
                            {
                                // Filter out unused Xsens MVN auxiliary datagrams (metadata/scaling/timecode/etc.)
                                // at the Windows UDP socket so only MXTP02 (pose) and MXTP23 (trackers) cross TCP.
                                if (data.Length >= 6
                                    && data[0] == (byte)'M' && data[1] == (byte)'X'
                                    && data[2] == (byte)'T' && data[3] == (byte)'P')
                                {
                                    bool isPose02 = (data[4] == (byte)'0' && data[5] == (byte)'2');
                                    bool isTrk23  = (data[4] == (byte)'2' && data[5] == (byte)'3');
                                    if (!isPose02 && !isTrk23)
                                    {
                                        continue;
                                    }
                                }
                                Interlocked.Increment(ref _udpPacketsTotal);
                                EnqueueFrame(STREAM_XSENS_UDP, 0, qpcNs, data, data.Length);
                            }
                        }
                        catch (SocketException sex)
                        {
                            if (sex.SocketErrorCode == SocketError.TimedOut)
                            {
                                continue;
                            }
                            throw;
                        }
                    }
                }
                catch (Exception ex)
                {
                    _udpBound = false;
                    _udpError = ex.Message;
                    if (!token.IsCancellationRequested)
                    {
                        Console.WriteLine(string.Format("[Relay] UDP :{0} warning: {1}", _udpPort, ex.Message));
                        token.WaitHandle.WaitOne(2000);
                    }
                }
                finally
                {
                    _udpBound = false;
                    if (udp != null)
                    {
                        try { udp.Close(); } catch { }
                    }
                }
            }
        }

        private string[] GetSerialCandidates()
        {
            if (!_autoComPort)
            {
                return _candidatePorts;
            }
            if (_candidatePorts.Length > 0)
            {
                return _candidatePorts;
            }
            string[] names = SerialPort.GetPortNames();
            if (names == null || names.Length == 0)
            {
                return new string[0];
            }
            Array.Sort(names, StringComparer.OrdinalIgnoreCase);
            return names;
        }

        private void SerialReceiverLoop()
        {
            CancellationToken token = _cts.Token;
            byte[] readBuf = new byte[4096];
            int candidateIdx = 0;

            while (!token.IsCancellationRequested)
            {
                string[] candidates = GetSerialCandidates();
                if (candidates.Length == 0)
                {
                    _serialOpen = false;
                    _activeComPort = "";
                    _serialError = "No COM port found";
                    token.WaitHandle.WaitOne(1500);
                    continue;
                }

                string portName = candidates[candidateIdx % candidates.Length];
                bool multiCandidates = _autoComPort && candidates.Length > 1;
                bool receivedAnyBytes = false;

                SerialPort sp = null;
                try
                {
                    sp = new SerialPort(portName, _baud, Parity.None, 8, StopBits.One);
                    sp.ReadTimeout = 200;
                    sp.ReadBufferSize = 65536;
                    sp.Open();
                    _serialOpen = true;
                    _activeComPort = portName;
                    _serialError = "";
                    Console.WriteLine(string.Format("[Relay] Opened TB100 serial {0} @ {1}", portName, _baud));

                    Stream baseStream = sp.BaseStream;
                    Stopwatch silenceSw = Stopwatch.StartNew();
                    while (!token.IsCancellationRequested && sp.IsOpen)
                    {
                        try
                        {
                            int n = baseStream.Read(readBuf, 0, readBuf.Length);
                            ulong qpcNs = GetQpcNanoseconds();
                            if (n > 0)
                            {
                                receivedAnyBytes = true;
                                silenceSw.Restart();
                                Interlocked.Add(ref _serialBytesTotal, n);
                                Interlocked.Increment(ref _serialChunksTotal);
                                EnqueueFrame(STREAM_TB100_RAW, 0, qpcNs, readBuf, n);
                            }
                            else
                            {
                                Console.WriteLine(string.Format("[Relay] Serial {0} EOF; closing and reconnecting...", portName));
                                break;
                            }
                        }
                        catch (TimeoutException)
                        {
                            if (silenceSw.ElapsedMilliseconds >= 3000)
                            {
                                Console.WriteLine(string.Format("[Relay] Serial {0} silent for 3s; closing and reconnecting...", portName));
                                break;
                            }
                            continue;
                        }
                    }
                }
                catch (Exception ex)
                {
                    _serialOpen = false;
                    _serialError = ex.Message;
                    if (!token.IsCancellationRequested)
                    {
                        Console.WriteLine(string.Format("[Relay] Serial {0} unavailable ({1})", portName, ex.Message));
                    }
                }
                finally
                {
                    _serialOpen = false;
                    if (sp != null)
                    {
                        try { if (sp.IsOpen) sp.Close(); } catch { }
                        try { sp.Dispose(); } catch { }
                    }
                }

                if (token.IsCancellationRequested)
                {
                    break;
                }

                if (receivedAnyBytes)
                {
                    // Retry the previously active port once immediately (after brief BT RFCOMM teardown
                    // pause) before cycling to sibling candidates.
                    token.WaitHandle.WaitOne(500);
                }
                else if (multiCandidates)
                {
                    candidateIdx = (candidateIdx + 1) % candidates.Length;
                    // Pause briefly between sibling candidates; longer backoff after a full scan round.
                    int waitMs = (candidateIdx == 0) ? 1500 : 250;
                    token.WaitHandle.WaitOne(waitMs);
                }
                else
                {
                    token.WaitHandle.WaitOne(1500);
                }
            }
        }

        private void TelemetryLoop()
        {
            CancellationToken token = _cts.Token;
            long prevUdp = 0;
            long prevSerBytes = 0;
            long prevSerChunks = 0;

            while (!token.IsCancellationRequested)
            {
                token.WaitHandle.WaitOne(1000);
                if (token.IsCancellationRequested) break;

                long curUdp = Interlocked.Read(ref _udpPacketsTotal);
                long curSerBytes = Interlocked.Read(ref _serialBytesTotal);
                long curSerChunks = Interlocked.Read(ref _serialChunksTotal);
                long dUdp = curUdp - prevUdp;
                long dSerBytes = curSerBytes - prevSerBytes;
                long dSerChunks = curSerChunks - prevSerChunks;
                prevUdp = curUdp;
                prevSerBytes = curSerBytes;
                prevSerChunks = curSerChunks;

                byte flags = 0;
                if (_serialOpen) flags |= 1;
                if (_udpBound) flags |= 2;

                string json = string.Format(
                    "{{\"com_port\":\"{0}\",\"serial_open\":{1},\"udp_port\":{2},\"udp_bound\":{3},\"udp_pps\":{4},\"serial_bps\":{5},\"dropped\":{6}}}",
                    (_activeComPort ?? "").Replace("\\", "\\\\").Replace("\"", "\\\""),
                    _serialOpen ? "true" : "false",
                    _udpPort,
                    _udpBound ? "true" : "false",
                    dUdp,
                    dSerBytes,
                    Interlocked.Read(ref _droppedFramesTotal));
                byte[] hbBytes = Encoding.UTF8.GetBytes(json);
                EnqueueFrame(STREAM_HEARTBEAT, flags, GetQpcNanoseconds(), hbBytes, hbBytes.Length);

                string tcpLabel = _tcpConnected ? "CONNECTED" : "WAITING";
                string udpLabel = !_enableUdp ? "DISABLED" : (_udpBound ? string.Format("{0} pkt/s", dUdp) : "ERR");
                string serLabel = !_enableSerial
                    ? "DISABLED"
                    : (_serialOpen
                        ? string.Format("{0} ({1} chunks/s, {2:F1} KB/s)", _activeComPort, dSerChunks, dSerBytes / 1024.0)
                        : "SEARCHING");

                Console.WriteLine(string.Format(
                    "[Relay] TCP({0}:{1})={2} | XsensUDP(:{3})={4} | TB100={5}",
                    _wslHost, _wslPort, tcpLabel, _udpPort, udpLabel, serLabel));
            }
        }

        public void Dispose()
        {
            Stop();
            WaitForExit(1500);
            try { _cts.Dispose(); } catch { }
            try { _sendQueue.Dispose(); } catch { }
        }
    }
}
"@

if (-not ("ImuhoiRelay.WinSensorRelay" -as [type])) {
    Add-Type -TypeDefinition $csharpSource -ReferencedAssemblies @("System.dll")
}

[string[]]$candidatePorts = @()
$autoCom = $false
if (-not $DisableSerial) {
    $autoCom = ($ComPort.ToUpperInvariant() -eq "AUTO")
    $candidatePorts = [string[]]@(Resolve-CandidateComPorts -Requested $ComPort)
}

Write-Host "==================================================================" -ForegroundColor DarkCyan
Write-Host " IMUHOI Capture Studio - Windows .NET Hardware Relay (IMHR v1)" -ForegroundColor Cyan
Write-Host (" Target WSL TCP : {0}:{1}" -f $WslHost, $WslPort) -ForegroundColor Gray
Write-Host (" Xsens MVN UDP  : {0}" -f ($(if ($DisableUdp) { "DISABLED" } else { "0.0.0.0:$UdpPort" }))) -ForegroundColor Gray
$serialSummary = if ($DisableSerial) {
    "DISABLED"
} elseif ($candidatePorts.Length -gt 0) {
    ("{0} @ {1}" -f ($candidatePorts -join " -> "), $Baud)
} else {
    "AUTO-SCAN @ $Baud"
}
Write-Host (" TB100 Serial   : {0}" -f $serialSummary) -ForegroundColor Gray
Write-Host " Press Ctrl+C to stop." -ForegroundColor DarkGray
Write-Host "==================================================================" -ForegroundColor DarkCyan

$relay = New-Object ImuhoiRelay.WinSensorRelay(
    $candidatePorts,
    $autoCom,
    $Baud,
    $UdpPort,
    $WslHost,
    $WslPort,
    (-not $DisableSerial.IsPresent),
    (-not $DisableUdp.IsPresent),
    $ExitOnServerShutdown.IsPresent
)

$cancelHandler = [ConsoleCancelEventHandler]{
    param($sender, $eventArgs)
    $eventArgs.Cancel = $true
    Write-Host "`n[Relay] Stopping..." -ForegroundColor Yellow
    $relay.Stop()
}
[Console]::add_CancelKeyPress($cancelHandler)

try {
    $relay.Start()
    $relay.WaitForExit()
} finally {
    [Console]::remove_CancelKeyPress($cancelHandler)
    $relay.Dispose()
    Write-Host "[Relay] Stopped cleanly." -ForegroundColor Green
}
