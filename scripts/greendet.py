import cv2, numpy as np, sys, json
def det(path, target=(660,440), min_area=1500):
    im=cv2.imread(path); hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    m=cv2.inRange(hsv,np.array((40,40,60)),np.array((86,255,255)))
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((5,5),np.uint8)); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    n,lab,st,cen=cv2.connectedComponentsWithStats(m)
    c=[(np.hypot(*(cen[i]-target)),i) for i in range(1,n) if st[i,4]>=min_area]
    out=None
    if c:
        i=min(c)[1]; out=dict(u=float(cen[i][0]),v=float(cen[i][1]),area=int(st[i,4]),w=int(st[i,2]),h=int(st[i,3]))
        cv2.circle(im,(int(out['u']),int(out['v'])),14,(0,0,255),3)
    cv2.drawMarker(im,target,(255,0,0),cv2.MARKER_CROSS,40,3)
    cv2.imwrite(path.replace('.jpg','_s.jpg'),cv2.resize(im,(640,360)))
    return out
if __name__=='__main__': print(json.dumps(det(sys.argv[1])))
