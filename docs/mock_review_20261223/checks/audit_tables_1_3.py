# Recompute every quantitative claim of the manuscript from its own tables (transcribed from the PDF).
import numpy as np
D=['OMOMO','IMHD2','BEHAVE','HODome','PAHOI']
T1={ # Obj,HOI,Root per dataset
'DIP*':[(66.63,68.61,None),(301.83,297.66,None),(88.10,95.99,None),(162.36,171.92,None),(25.99,30.39,None)],
'TIP*':[(34.64,35.81,11.38),(354.20,337.25,55.54),(126.25,134.08,27.28),(198.22,206.24,28.00),(15.01,17.74,7.27)],
'TransPose*':[(26.24,33.15,15.28),(324.84,325.78,29.94),(84.91,100.96,23.92),(169.37,178.94,33.05),(11.84,21.92,15.16)],
'GlobalPose*':[(18.91,20.51,7.17),(270.24,262.96,43.12),(83.90,97.58,20.84),(116.14,128.71,23.69),(8.29,11.72,6.65)],
'IMU-HOI':[(13.94,13.17,6.56),(33.68,22.64,22.42),(33.73,28.84,16.71),(35.51,29.58,21.35),(17.34,21.36,6.75)],
'IMU-HOI++':[(10.63,8.58,5.16),(31.71,16.22,21.09),(21.37,16.61,16.30),(24.24,16.66,20.03),(8.43,6.91,5.42)]}
A={k:np.array([[np.nan if x is None else x for x in r] for r in v]) for k,v in T1.items()}
o,b=A['IMU-HOI++'],A['IMU-HOI']
print('T1 means  IMU-HOI',b.mean(0).round(3),' ++',o.mean(0).round(3),' reduction of means %',(100*(1-o.mean(0)/b.mean(0))).round(1))
print('T1 per-dataset reduction % (Obj,HOI,Root):'); 
for d,x in zip(D,100*(1-o/b)): print('  ',d,x.round(1))
print('mean of per-dataset reductions',(100*(1-o/b)).mean(0).round(1))
ext=np.array([A[k][:,2] for k in ['TIP*','TransPose*','GlobalPose*']])
print('Root vs strongest EXTERNAL baseline %',(100*(1-o[:,2]/np.nanmin(ext,0))).round(1), ' vs IMU-HOI %',(100*(1-o[:,2]/b[:,2])).round(1))
print('shares of the summed Obj gain',((b-o)[:,0]/(b-o)[:,0].sum()*100).round(1),' HOI',((b-o)[:,1]/(b-o)[:,1].sum()*100).round(1))
T2={'OMOMO':[(11.31,17.44,11.07),(11.69,10.11,7.56)],'IMHD2':[(43.97,43.39,18.37),(24.83,15.65,16.41)],'BEHAVE':[(20.90,25.74,11.14),(16.44,15.29,10.04)]}
R=np.array([v[0] for v in T2.values()]); N=np.array([v[1] for v in T2.values()])
print('\nT2 means',R.mean(0).round(2),N.mean(0).round(2),'red %',(100*(1-N.mean(0)/R.mean(0))).round(1)); print((100*(1-N/R)).round(1))
# Table 3
T3={
'DIP*':dict(base=[(66.63,68.61,3.94,None),(301.83,297.66,6.56,None),(88.10,95.99,3.96,None),(162.36,171.92,7.82,None),(25.99,30.39,3.09,None)],
 wo=[(11.72,10.07,3.94,None),(27.47,17.29,6.56,None),(16.32,15.70,3.96,None),(26.37,20.30,7.82,None),(9.63,8.23,3.09,None)],
 full=[(11.15,9.93,3.38,None),(25.73,17.13,5.80,None),(16.27,15.66,3.63,None),(24.94,20.38,6.28,None),(8.55,7.99,2.70,None)]),
'TIP*':dict(base=[(34.64,35.81,3.55,11.38),(354.20,337.25,5.39,55.54),(126.25,134.08,4.01,27.28),(198.22,206.24,4.22,28.00),(15.01,17.74,2.80,7.27)],
 wo=[(15.33,10.09,3.55,11.38),(64.33,16.18,5.39,55.54),(28.65,17.02,4.01,27.28),(28.83,16.60,4.22,28.00),(10.28,7.24,2.80,7.27)],
 full=[(12.78,10.04,3.35,8.33),(63.36,16.10,5.31,54.54),(27.90,17.00,3.91,26.46),(27.88,16.59,4.11,26.88),(9.20,7.19,2.51,6.31)]),
'TransPose*':dict(base=[(26.24,33.15,3.67,15.28),(324.84,325.78,4.47,29.94),(84.91,100.96,3.67,23.92),(169.37,178.94,3.71,33.05),(11.84,21.92,2.61,15.16)],
 wo=[(19.12,9.70,3.67,15.28),(37.76,15.48,4.47,29.94),(26.59,16.79,3.67,23.92),(33.32,16.93,3.71,33.05),(16.46,7.36,2.61,15.16)],
 full=[(12.73,9.57,3.14,8.63),(37.97,15.47,4.53,30.22),(25.00,16.73,3.52,23.14),(32.02,16.95,3.57,32.24),(13.46,7.37,2.22,10.80)]),
'GlobalPose*':dict(base=[(18.91,20.51,2.46,7.17),(270.24,262.96,4.85,43.12),(83.90,97.58,3.24,20.84),(116.14,128.71,3.17,23.69),(8.29,11.72,1.81,6.65)],
 wo=[(11.68,8.42,2.46,7.17),(48.37,15.23,4.85,43.12),(23.80,16.75,3.24,20.84),(25.50,16.70,3.17,23.69),(9.42,6.99,1.81,6.65)],
 full=[(10.52,8.41,2.41,5.97),(48.06,15.19,4.83,42.62),(23.54,16.76,3.19,20.51),(25.04,16.69,3.14,23.37),(9.15,6.96,1.79,6.11)]),
'Ours':dict(wo=[(12.03,8.59,2.75,6.56),(32.85,16.27,4.28,22.42),(21.73,16.57,3.63,16.71),(25.43,16.69,3.57,21.35),(9.78,6.93,1.96,6.75)],
 full=[(10.63,8.58,2.68,5.16),(31.71,16.22,4.24,21.09),(21.37,16.61,3.58,16.30),(24.24,16.66,3.56,20.03),(8.43,6.91,1.96,5.42)])}
f=lambda v:np.array([[np.nan if x is None else x for x in r] for r in v],float)
print('\nT3: refinement delta (full - w/o Ref.) per host: Obj,HOI,Pos,Root')
for h,v in T3.items():
    print(' ',h); 
    for d,x in zip(D,f(v['full'])-f(v['wo'])): print('     ',d,x.round(2))
print('T3: does attaching reduce Obj/HOI on every host-dataset? (full-base)')
for h,v in T3.items():
    if 'base' in v:
        dd=f(v['full'])-f(v['base']); dw=f(v['wo'])-f(v['base'])
        print('  ',h,'Obj full-base',dd[:,0].round(2),' wo-base',dw[:,0].round(2))
print('HOI across hosts per dataset (full):'); 
for i,d in enumerate(D): print('   ',d,{h:f(v['full'])[i,1] for h,v in T3.items()})
print('Pos: ours vs hosts (base):'); 
for i,d in enumerate(D): print('   ',d,'ours',f(T3['Ours']['full'])[i,2],{h:f(v['base'])[i,2] for h,v in T3.items() if 'base' in v})
print('IMHD2 Obj vs Root ordering:',{h:(f(v['full'])[1,0],f(v['full'])[1,3]) for h,v in T3.items()})
print('refinement relative Obj gain in Ours',(100*(1-f(T3['Ours']['full'])[:,0]/f(T3['Ours']['wo'])[:,0])).round(1),' Root',(100*(1-f(T3['Ours']['full'])[:,3]/f(T3['Ours']['wo'])[:,3])).round(1),'Pos',(100*(1-f(T3['Ours']['full'])[:,2]/f(T3['Ours']['wo'])[:,2])).round(1))
print('Best Obj overall vs ours in T3 (full rows):'); 
for i,d in enumerate(D): print('   ',d,{h:f(v['full'])[i].round(2).tolist() for h,v in T3.items()})
