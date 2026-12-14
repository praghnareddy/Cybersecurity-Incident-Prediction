function predict(raw,m){
 if(raw.length!==10||raw.some((v,i)=>!Number.isFinite(v)||v<0||v>1e15||!(i%2)&&!Number.isInteger(v)))throw Error('Use nonnegative values up to 10¹⁵ and whole complaint counts.');
 const x=raw.map(Math.log1p);
 let s=[0,0,0,0];
 if(m.coef)s=m.coef.map((w,i)=>w.reduce((a,b,j)=>a+b*(x[j]-m.mean[j])/m.sd[j],m.bias[i]));
 if(m.trees)for(const t of m.trees){
 let n=t[0];while(n.length>1)n=t[Math.fround(x[n[0]])<=n[1]?n[2]:n[3]];
 n[0].forEach((v,i)=>s[i]+=v)}
 if(m.boost)m.boost.forEach((t,i)=>{
 while(t.children){let id=Math.fround(x[+t.split.slice(1)])<Math.fround(t.split_condition)?t.yes:t.no;t=t.children.find(c=>c.nodeid===id)}
 s[i%4]+=t.leaf});
 return s.indexOf(Math.max(...s))
}
