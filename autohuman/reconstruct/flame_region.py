"""Topology-only frontal FLAME selection retaining native eyeballs."""
import numpy as np


def fill_image_holes(mask):
    """Fill only enclosed background components; preserve the exterior (8-connected)."""
    import cv2
    binary=np.asarray(mask,dtype=bool)
    if binary.ndim!=2 or not binary.size:raise ValueError('A nonempty 2D mask is required')
    padded=np.pad(binary.astype(np.uint8),1)
    flooded=padded.copy()
    cv2.floodFill(flooded,None,(0,0),2,flags=8)
    return (padded.astype(bool)|(flooded==0))[1:-1,1:-1]


def frontal_topology(faces,regions,num_vertices):
    """Select frontal skin plus both complete eyeballs before rasterizing."""
    faces=np.asarray(faces,dtype=np.int64)
    required=['face','forehead','left_ear','right_ear','neck','scalp','left_eyeball','right_eyeball']
    if any(k not in regions for k in required):raise ValueError('Complete FLAME semantic vertex masks required')
    keep=np.zeros(num_vertices,bool)
    keep[np.union1d(regions['face'],regions['forehead'])]=True
    for eye in ['left_eyeball','right_eyeball']:keep[np.asarray(regions[eye],dtype=int)]=True
    excluded=['left_ear','right_ear','neck','scalp']
    for key in excluded:keep[np.asarray(regions[key],dtype=int)]=False
    selected=faces[keep[faces].all(1)]
    if len(selected)<100:raise ValueError('Empty or incompatible frontal FLAME topology')
    ids=np.unique(selected);mapping=np.full(num_vertices,-1,dtype=np.int64);mapping[ids]=np.arange(len(ids))
    return ids,mapping[selected],{
        'selection':'semantic face + forehead + native eyeballs minus ears, scalp and neck',
        'original_vertices':num_vertices,'original_faces':len(faces),'frontal_vertices':len(ids),
        'frontal_faces':len(selected),'removed_regions':excluded,
        'eyeballs_retained':{key:int(np.isin(regions[key],ids).sum()) for key in ['left_eyeball','right_eyeball']},
        'synthetic_caps':False,'post_render_hole_filling':False}


def combine_masks(alpha,flame,hair):
    alpha=np.asarray(alpha,dtype=np.float64);flame=np.asarray(flame,dtype=np.float64);hair=np.asarray(hair,dtype=np.float64)
    if alpha.shape!=flame.shape or alpha.shape!=hair.shape:raise ValueError('Mask resolutions differ')
    if any(not np.isfinite(a).all() or a.min()<0 or a.max()>1 for a in [alpha,flame,hair]):raise ValueError('Masks must be finite in [0,1]')
    return np.rint(alpha*flame*(1-hair)*255).astype(np.uint8)
