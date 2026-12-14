const fs=require('node:fs'),assert=require('node:assert/strict');
const {DATA,predict}=Function(fs.readFileSync('model.js','utf8')+fs.readFileSync('engine.js','utf8')+';return {DATA,predict}')();
for(const [key,m] of Object.entries(DATA.models)){
 const y=DATA.examples.map(x=>predict(x,m));
 assert.deepEqual(y,m.pred,key);
 const matrix=Array.from({length:4},()=>[0,0,0,0]);
 y.forEach((v,i)=>matrix[DATA.labels[i]][v]++);
 assert.deepEqual(matrix,m.cm);
 console.log(key, y.length,'passed')
}
for(const v of [-1,.1,NaN,Infinity])assert.throws(()=>predict([v,...Array(9).fill(1)],DATA.models.XGBoost));
