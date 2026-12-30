import numpy as np
D=['OMOMO','IMHD2','BEHAVE','HODome','PAHOI']
# Table 4: L-F1,R-F1,M-F1,J-Acc,Seg,Evt
c=np.array([[91.6,91.3,95.9,83.2,61.8,55.3],[89.9,95.5,70.1,79.9,7.7,5.8],[78.0,77.6,88.1,70.0,7.8,10.2],[80.8,83.9,86.0,75.3,5.9,7.2],[93.2,94.1,96.7,89.6,87.9,79.5]])
o=np.array([[95.8,96.0,98.1,91.2,87.6,84.7],[90.6,96.1,70.2,82.2,40.5,23.3],[84.6,84.9,92.1,80.5,37.3,30.8],[91.7,92.5,93.9,88.8,45.4,35.1],[92.1,92.6,97.3,90.5,84.5,80.9]])
print('T4 means',c.mean(0).round(2),o.mean(0).round(2),'diff',(o.mean(0)-c.mean(0)).round(2))
print('ratio Seg/Evt',(o/c)[:,4:].round(2).tolist(),'diff OMOMO',(o-c)[0,4:])
# Table 5
r={'IMU-HOI':[33.68,22.64,33.73,28.84,35.51,29.58],'OurInt+IHobj':[41.12,31.82,43.67,46.47,31.67,28.25],'IHint+OurObj':[36.96,16.95,24.29,18.29,24.59,16.61],'Full':[31.71,16.22,21.37,16.61,24.24,16.66]}
M={k:(np.mean(v[0::2]),np.mean(v[1::2])) for k,v in r.items()}
print('\nT5 means',{k:tuple(np.round(v,2)) for k,v in M.items()})
b=M['IMU-HOI']
for k,v in M.items(): print('   ',k,'vs IMU-HOI %',tuple(round(100*(x/y-1),1) for x,y in zip(v,b)))
gO=b[0]-M['Full'][0]; gH=b[1]-M['Full'][1]
print('share of the total gain from object module alone: Obj %.1f%%  HOI %.1f%%'%(100*(b[0]-M['IHint+OurObj'][0])/gO,100*(b[1]-M['IHint+OurObj'][1])/gH))
print('interaction module contribution on top of our object module: ',[(round(r['IHint+OurObj'][i]-r['Full'][i],2)) for i in range(6)])
print('  relative %',[(round(100*(1-r['Full'][i]/r['IHint+OurObj'][i]),1)) for i in range(6)])
print('interaction module on top of IMU-HOI object (negative = worse):',[(round(r['IMU-HOI'][i]-r['OurInt+IHobj'][i],2)) for i in range(6)])
# Table 6
t={'IMU-only':[24.27,26.49,1.54,430.38,432.43,10.22,182.52,203.42,2.04,309.47,339.73,1.70,15.76,20.18,0.88],
'FKLatch':[12.64,12.29,3.82,59.65,50.31,33.89,39.65,43.61,14.60,35.07,36.96,13.17,8.93,9.92,1.83],
'wo_state':[11.94,10.16,5.60,32.12,16.87,26.44,26.43,20.91,6.09,27.71,20.89,13.82,8.85,7.71,4.57],
'wo_fusion':[11.62,9.79,3.81,36.65,16.69,14.07,22.64,17.01,5.20,25.09,17.54,4.62,8.57,7.56,2.74],
'Full':[10.63,8.58,3.40,31.71,16.22,12.77,21.37,16.61,3.79,24.24,16.66,3.83,8.43,6.91,2.39]}
P={k:np.array(v).reshape(5,3) for k,v in t.items()}
print('\nT6 means',{k:v.mean(0).round(2).tolist() for k,v in P.items()})
F=P['Full']
for k in ['FKLatch','wo_state','wo_fusion']:
    print('  Full vs',k,'mean reduction % Obj/HOI',(100*(1-F.mean(0)/P[k].mean(0))).round(1)[:2],'jit ratio',round(P[k].mean(0)[2]/F.mean(0)[2],2))
    print('     per dataset reduction % Obj,HOI',(100*(1-F/P[k]))[:,:2].round(1).tolist())
IH=np.array([[13.94,13.17],[33.68,22.64],[33.73,28.84],[35.51,29.58],[17.34,21.36]])
print('  Non-learned FK-latch vs IMU-HOI Obj (neg = rule better):',(P['FKLatch'][:,0]-IH[:,0]).round(2),' HOI',(P['FKLatch'][:,1]-IH[:,1]).round(2))
g=IH.mean(0)-F.mean(0)[:2]
for k in ['wo_state','wo_fusion']:
    print('  of the mean IMU-HOI -> full gain, share already present in',k,(100*(IH.mean(0)-P[k].mean(0)[:2])/g).round(1))
print('  excluding IMHD2: wo_state vs full Obj',P['wo_state'][[0,2,3,4],0].mean().round(2),F[[0,2,3,4],0].mean().round(2))
# Table 7
q={'S':[(16.22,15.31,3.30,6.60),(12.19,10.14,3.29,6.26)],'O':[(17.31,15.70,2.99,7.80),(14.18,13.44,2.98,6.42)],'B':[(17.49,16.21,3.24,7.26),(13.46,12.14,3.24,6.53)],'All':[(17.00,15.62,3.10,7.39),(13.52,12.32,3.09,6.38)],'BEH':[(33.17,32.03,3.93,17.19),(25.19,20.56,3.88,17.73)]}
print('\nT7 reductions %'); 
for k,v in q.items(): print('  ',k,(100*(1-np.array(v[1])/np.array(v[0]))).round(1))
n=dict(S=467,O=941,B=135); 
for i,m in enumerate(['IMU-HOI','++']): print('  clip-weighted All',m,(sum(n[k]*np.array(q[k][i]) for k in n)/1543).round(2))
print('  unseen-object gap: O-S',(np.array(q['O'][1])-np.array(q['S'][1])).round(2),' B-S',(np.array(q['B'][1])-np.array(q['S'][1])).round(2))
print('  vs main split OMOMO full 10.63/8.58: S',(12.19-10.63,10.14-8.58),'O',(round(14.18-10.63,2),round(13.44-8.58,2)))
# Table 8
s=np.array([[10.63,8.58,2.68,4.06,5.16],[31.71,16.22,4.24,6.39,21.09],[21.37,16.61,3.58,6.20,16.30],[24.24,16.66,3.56,5.75,20.03],[8.43,6.91,1.96,2.69,5.42]])
j=np.array([[10.68,8.82,2.80,4.18,5.66],[28.01,15.67,3.45,5.83,18.08],[21.22,17.40,3.64,6.31,16.51],[20.35,15.95,3.61,5.92,17.06],[7.33,6.23,2.02,2.79,5.00]])
print('\nT8 means',s.mean(0).round(2),j.mean(0).round(2)); print((j-s).round(2))
print('Pos mean excluding IMHD2: single',s[[0,2,3,4],2].mean().round(3),'joint',j[[0,2,3,4],2].mean().round(3))
# Efficiency
print('\nparams',6.8+1.6+2.7,'flops',round(.61+.17+.24,2),'fps',round(1000/13.3,1),'x realtime',round((1000/30)/13.3,2), 'lookahead',round(10/30,3))
print('IMHD synth offsets: ours synthetic would be',31.71-1.12,16.22-1.27)
print('fig10 59 frames = %.2f s'%(59/30))
