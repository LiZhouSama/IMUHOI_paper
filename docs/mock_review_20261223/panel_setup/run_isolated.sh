#!/bin/bash
# Usage: run_isolated.sh <gpt|gpt-sol|claude> <prompt_file> <log_file> [resume_session_id]
# Runs one headless reviewer in a filesystem sandbox that contains only the review packet:
# project drives, the project memory and all other temporary files are hidden.
set -u
S=/tmp/claude-1000/s/583469538715/scratchpad/panel
ROUTE=$1; PROMPT=$2; LOG=$3; RESUME=${4:-}
ARGS=(-p --output-format stream-json --verbose --strict-mcp-config --disable-slash-commands
      --allowedTools "Read,Glob,Grep,Bash,WebSearch,WebFetch"
      --tools "Read,Glob,Grep,Bash,WebSearch,WebFetch"
      --disallowedTools "Write,Edit,NotebookEdit,Agent,Task,Workflow,Skill,SendMessage,ListAgents,RemoteTrigger,CronCreate,PushNotification,SavePlugin")
case $ROUTE in
  gpt|gpt-sol) ARGS+=(--agents "$(cat /home/l/.config/shunt/agents.json)" --agent "$ROUTE") ;;
  claude)      ARGS+=(--effort xhigh) ;;
esac
[ -n "$RESUME" ] && ARGS+=(--resume "$RESUME")
exec bwrap --dev-bind / / --proc /proc --tmpfs /mnt/d --tmpfs /mnt/c --tmpfs /tmp \
  --ro-bind "$S/packet" /tmp/review --bind "$S/claude_projects" /home/l/.claude/projects \
  --chdir /tmp/review \
  env -u CLAUDECODE -u CLAUDE_CODE_CHILD_SESSION -u CLAUDE_CODE_SESSION_ID -u CLAUDE_PID -u CLAUDE_EFFORT \
      -u CLAUDE_CODE_MESSAGING_SOCKET -u CLAUDE_CODE_MESSAGING_TOKEN -u CLAUDE_CODE_SSE_PORT -u CLAUDE_CODE_CHILD_NOTES_DIR \
  claude "${ARGS[@]}" < "$PROMPT" > "$LOG" 2> "$LOG.err"
