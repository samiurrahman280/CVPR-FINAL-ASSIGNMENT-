"""python build_boxtool.py images.zip box_photos_240.csv boxes_draft.csv boxtool.template.html DeepWeeds_box_tool.html"""
import csv,zipfile,base64,json,sys
zf,photos,draft,template,out=sys.argv[1:]
z=zipfile.ZipFile(zf); r=sorted(csv.DictReader(open(photos)),key=lambda x:(x['Species'],x['Filename']))
P=[[x['Filename'],x['Species'],base64.b64encode(z.read(x['Filename'])).decode()] for x in r]; assert len(P)==240
D={}
for x in csv.DictReader(open(draft)):
    d=D.setdefault(x['Filename'],[x['status'],[],int(x['unsure']=='yes')])
    if x['x0']!='': d[1].append([int(x[k]) for k in ('x0','y0','x1','y1')])
assert set(D)=={p[0] for p in P}
j=lambda v:json.dumps(v,separators=(',',':'))
open(out,'w').write(open(template).read().replace('/*DRAFT*/',j([D[p[0]] for p in P])).replace('/*PHOTOS*/',j(P)))
