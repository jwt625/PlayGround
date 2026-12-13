import * as T from 'three'
// One continuous surface of revolution. Only the collar owns the top disk.
// Matching rim vertices eliminate overlapping caps across both camera shots.
export function addCarrier(parent,silicon,gate){
 const segments=192
 const body=new T.CylinderGeometry(1.01,1.65,3.95,segments,1,true)
 body.translate(0,-2.025,0)
 const collar=new T.CylinderGeometry(1.01,1.01,.05,segments)
 collar.translate(0,-.025,0)
 // Remove the underside, leaving only the rim and its top disk.
 collar.setDrawRange(0,collar.groups[2].start)
 for(const [geometry,material] of [[body,silicon],[collar,gate]]){
  const o=new T.Mesh(geometry,material);o.castShadow=o.receiveShadow=true;parent.add(o)
 }
}
