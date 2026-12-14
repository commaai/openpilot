"""Build a local, self-contained review of out-of-fold predictions."""
import argparse
import json
from pathlib import Path

import numpy as np

from openpilot.tools.longitudinal_maneuvers.revanced.evaluate import events, runs


def export(data, destination):
  target = data['targets'][:, 0]
  prediction = data['predictions'][:, 0]
  aligned = data['aligned']
  time = data['time']
  clips = []
  stationary = aligned & (data['speed'] < 0.1)
  sustained = np.convolve(stationary.astype(int), np.ones(41), mode='same') == 41
  for name, mask in [('Gas while braking', (target < -0.4) & (prediction > 0.2)),
                     ('Gas at rest', stationary & (prediction > 0.2)),
                     ('Gas during sustained standstill', sustained & (prediction > 0.2)),
                     ('Braking while accelerating', (target > 0.4) & (prediction < -0.2))]:
    for start, end in runs(aligned & mask):
      clips.append((name, start, end))
  clips.extend(events(data))
  labels = ['No pulse', 'Turn left', 'Turn right', 'Change left', 'Change right', 'Keep left', 'Keep right']
  if 'desire' in data:
    for label, name in enumerate(labels[1:], 1):
      for start, end in runs(data['desire'] == label):
        clips.append((name, start, end))
  rows = []
  for name, start, end in clips:
    error = np.median(abs(prediction[start:end]-target[start:end]))
    rows.append([name, int(start), int(end), round(float(error), 3)])
  series = np.column_stack((time, target, data['action'], data['baseline'], prediction, data['speed'], data['present']))
  series[~aligned, 1:] = np.nan
  samples = json.dumps(series.round(3).tolist(), separators=(',', ':')).replace('NaN', 'null')
  destination.write_text(PAGE.replace('__SAMPLES__', samples).replace('__CLIPS__', json.dumps(rows)))


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Model Y · Maneuver review</title>
<style>
body{font:16px system-ui;background:#f7f8fa;color:#182433;max-width:1100px;margin:4vw auto;padding:0 18px}
h1{font-size:clamp(24px,4vw,42px);margin:12px 0}p{line-height:1.55}
header{letter-spacing:.14em;font-weight:700;font-size:12px;color:#146c66}
select,button{font:inherit;border:1px solid #bdc8d0;background:white;border-radius:6px;padding:8px;max-width:100%}
nav{display:flex;flex-wrap:wrap;gap:8px}canvas{background:white;width:100%;margin:12px 0;display:block}
#stats{font-variant-numeric:tabular-nums;min-height:48px}label{margin-right:15px;display:inline-block;font-weight:600}
small{color:#42536a}
</style>
<header>MODEL Y &nbsp; / &nbsp; OPEN-LOOP REPLAY</header>
<h1>How closely did the fit follow you?</h1>
<p>Each prediction comes from a model trained on other stretches of this drive.
The shaded interval marks the maneuver. Gaps are excluded frames. Time is measured from the first carState.</p>
<nav><select id="kind"></select><select id="which"></select><button id="prev">Previous</button><button id="next">Next</button></nav>
<p id="score"></p><div id="legend"></div>
<canvas id="chart" width="1600" height="650"></canvas><div id="stats"></div>
<small>Acceleration in m/s². Your target is aEgo 150 ms after the prediction. Plan-long is reconstructed.
The fit is clipped to [−3.5, +2.0] without a jerk limit, gas boost or lead MPC. The model did not drive these examples.
Desire-conditioned examples use retrospective intent. The same drive was used for model selection. This does not measure closed-loop performance.</small>
<script>
const s=__SAMPLES__, events=__CLIPS__, $=id=>document.getElementById(id);
const kind=$('kind'), which=$('which'), chart=$('chart'), ctx=chart.getContext('2d');
const names=['Your target','Logged action','Plan-long','Fit','Speed','Hold current aEgo'];
const colors=['#0d1829','#b77908','#6756c2','#008479','#748599','#cc406d'];
let group=[], left,right;
for(const k of new Set(events.map(e=>e[0])))kind.add(new Option(k,k));
for(const i of [1,2,3,4,6]){
 const lab=document.createElement('label');lab.style.color=colors[i-1];
 lab.innerHTML='<input type="checkbox" id="l'+i+'" '+(i===6?'':'checked')+'>'+names[i-1];
 $('legend').append(lab);lab.onchange=()=>draw()
}
function choose(){
 group=events.filter(e=>e[0]===kind.value).sort((a,b)=>b[3]-a[3]);which.length=0;
 group.forEach((e,i)=>which.add(new Option((i+1)+' / '+group.length+' · '+s[e[1]][0].toFixed(2)+' s',i)));draw()
}
function draw(cursor){
 const [,a,b,err]=group[+which.value];left=Math.max(0,a-80);right=Math.min(s.length-1,b+80);
 $('score').textContent='Median absolute error '+err.toFixed(3)+' m/s²   ·   '+(s[b-1][0]-s[a][0]+.05).toFixed(2)+' seconds   ·   Worst error first';
 const max=Math.max(3,...s.slice(left,right+1).flatMap(row=>[row[1],row[2],row[3],row[4]].map(Math.abs)));
 const scale=Math.ceil(max),X=i=>90+(i-left)/(right-left)*1470,Y=v=>310-v*265/scale;
 ctx.clearRect(0,0,1600,650);ctx.fillStyle='#eaf3f7';ctx.fillRect(X(a),24,X(b)-X(a),556);
 ctx.font='22px system-ui';ctx.fillStyle='#465768';
 for(let j=-scale;j<=scale;j++){ctx.fillText(j,38,Y(j)+7);ctx.strokeStyle=j?'#dfe6ed':'#93a0ae';
 ctx.beginPath();ctx.moveTo(90,Y(j));ctx.lineTo(1560,Y(j));ctx.stroke()}
 for(let j=0;j<=7;j++){const i=Math.round(left+j*(right-left)/7);ctx.fillText(s[i][0].toFixed(1),X(i)-45,620)}
 for(const k of [6,2,3,1,4]){if(!$('l'+k).checked)continue;ctx.strokeStyle=colors[k-1];ctx.lineWidth=k===4||k===1?4:2.5;
 ctx.beginPath();let fresh=true;for(let i=left;i<=right;i++){const v=s[i][k];if(v===null){fresh=true;continue}
 if(fresh)ctx.moveTo(X(i),Y(v));else ctx.lineTo(X(i),Y(v));fresh=false}ctx.stroke()}
 const i=cursor??Math.floor((a+b-1)/2);ctx.strokeStyle='#64798c';ctx.lineWidth=1;ctx.beginPath();
 ctx.moveTo(X(i),24);ctx.lineTo(X(i),580);ctx.stroke();
 $('stats').textContent=s[i][0].toFixed(2)+' s    ·    '+(s[i][1]===null?'Excluded':
 names.map((n,k)=>n+' '+s[i][k+1].toFixed(2)+(k===4?' m/s':'')).join('    ·    '))
}
chart.onpointermove=e=>draw(Math.max(left,Math.min(right,Math.round(left+(right-left)*(e.offsetX/chart.clientWidth*1600-90)/1470))));
kind.onchange=choose;which.onchange=()=>draw();
for(const [id,d] of [['prev',-1],['next',1]])$(id).onclick=()=>{which.selectedIndex=(+which.value+d+group.length)%group.length;draw()};
choose()
</script></html>"""


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('predictions', type=Path)
  parser.add_argument('destination', type=Path)
  args = parser.parse_args()
  with np.load(args.predictions) as archive:
    export(dict(archive), args.destination)
