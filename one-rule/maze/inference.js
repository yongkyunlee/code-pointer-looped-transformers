// CPU inference on the exported PyTorch float32 weights. Rows are cell tokens.
function unpack(encoded) {
  const binary = atob(encoded.values);
  const bytes = Uint8Array.from(binary, char => char.charCodeAt(0));
  return {dims: encoded.dims, values: new Float32Array(bytes.buffer)};
}

function linear(x, w, bias) {
  const [nout, nin] = w.dims, cells = x.length / nin;
  const y = new Float32Array(cells * nout);
  for (let i = 0; i < cells; i++) {
    for (let o = 0; o < nout; o++) {
      let v = bias ? bias.values[o] : 0;
      for (let d = 0; d < nin; d++) v += x[i * nin + d] * w.values[o * nin + d];
      y[i * nout + o] = v;
    }
  }
  return y;
}

function layerNorm(x, w, b) {
  const n = w.dims[0], out = new Float32Array(x.length);
  for (let offset = 0; offset < x.length; offset += n) {
    let mean = 0, variance = 0;
    for (let j = 0; j < n; j++) mean += x[offset+j];
    mean /= n;
    for (let j = 0; j < n; j++) variance += (x[offset+j] - mean) ** 2;
    const scale = 1 / Math.sqrt(variance / n + 1e-5);
    for (let j = 0; j < n; j++)
      out[offset+j] = (x[offset+j] - mean) * scale * w.values[j] + b.values[j];
  }
  return out;
}

function add(a, b) {
  const out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = a[i] + b[i];
  return out;
}

function infer(grid, size, loops, cache, fixed) {
  if (!fixed) {
    const x = networks.untied.embed(grid);
    let h = x;
    for (let i = 0; i < 8; i++) h = networks.untied.step(h, x, size, i);
    fixed = networks.untied.read(h).map(v => v >= 0 ? 1 : 0);
  }
  if (!cache.length) cache.push(networks.tied.embed(grid));
  while (cache.length <= loops) {
    const i = 2 * (cache.length - 1), x = cache[0];
    const first = networks.tied.step(cache[cache.length-1], x, size, i);
    cache.push(networks.tied.step(first, x, size, i+1));
  }
  return {cache, fixed, tied: networks.tied.read(cache[loops]).map(v => v >= 0 ? 1 : 0)};
}

// Abramowitz and Stegun 7.1.26 approximates erf with absolute error < 1.5e-7.
function gelu(x) {
  const z = Math.abs(x) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * z);
  const p = (((((1.061405429*t - 1.453152027)*t) + 1.421413741)*t - 0.284496736)*t + 0.254829592)*t;
  return (x/2) * (1 + Math.sign(x) * (1 - p*Math.exp(-z*z)));
}

const offsets = new Map();
function relativeOffsets(size) {
  if (offsets.has(size)) return offsets.get(size);
  const n = size*size, row = new Uint8Array(n*n), col = new Uint8Array(n*n);
  for(let i=0;i<n;i++) {
    for(let j=0;j<n;j++){
      row[i*n+j]=Math.min(8,Math.max(-8,Math.floor(i/size)-Math.floor(j/size)))+8;
      col[i*n+j]=Math.min(8,Math.max(-8,i%size-j%size))+8;
    }
  }
  const rel={row,col};
  offsets.set(size,rel);
  return rel;
}

function attention(qkv, width, size, rowBias, colBias) {
  const n=size*size, heads=4, d=width/heads, rel=relativeOffsets(size);
  const out=new Float32Array(n*width), scores=new Float64Array(n), sums=new Float64Array(d);
  const scale=1/Math.sqrt(d);
  for (let i=0;i<n;i++) {
    const row=i*n;
    for (let h=0;h<heads;h++) {
      const q=i*3*width+h*d, bias=h*17;
      let max=-Infinity;
      for(let j=0;j<n;j++) {
        const k=j*3*width+width+h*d;
        let dot=0;
        for(let u=0;u<d;u++) dot+=qkv[q+u]*qkv[k+u];
        const score=dot*scale+rowBias[bias+rel.row[row+j]]+colBias[bias+rel.col[row+j]];
        scores[j]=score; if(score>max)max=score;
      }
      sums.fill(0);
      let denominator=0;
      for(let j=0;j<n;j++){
        const weight=Math.exp(scores[j]-max), v=j*3*width+2*width+h*d;
        denominator+=weight;
        for(let u=0;u<d;u++) sums[u]+=weight*qkv[v+u];
      }
      for(let u=0;u<d;u++)out[i*width+h*d+u]=sums[u]/denominator;
    }
  }
  return out;
}

class MazeNetwork {
  constructor(kind, weights) {
    this.kind=kind;
    this.w=Object.fromEntries(Object.entries(weights).map(([k,v])=>[k,unpack(v)]));
    this.width=this.w['embed.weight'].dims[1];
  }
  embed(grid) {
    const width=this.width, out=new Float32Array(grid.length*width);
    const embeddings=this.w['embed.weight'].values;
    for (let i=0;i<grid.length;i++) out.set(embeddings.subarray(grid[i]*width,(grid[i]+1)*width),i*width);
    return out;
  }
  step(h,x,size,i) {
    const base='blocks.'+(this.kind==='tied'? i%2:i)+'.';
    const get = name => this.w[base+name];
    const state = i>0 && i%2===0 ? add(h,x) : h;
    const v=layerNorm(state,get('norm1.weight'),get('norm1.bias'));
    const qkv=linear(v,get('qkv.weight'),get('qkv.bias'));
    const heads=attention(qkv,this.width,size,get('row_bias').values,get('col_bias').values);
    const residual=add(state,linear(heads,get('out.weight'),get('out.bias')));
    const normalized=layerNorm(residual,get('norm2.weight'),get('norm2.bias'));
    const hidden=linear(normalized,get('ff.0.weight'),get('ff.0.bias')).map(gelu);
    return add(residual,linear(hidden,get('ff.2.weight'),get('ff.2.bias')));
  }
  read(h) {
    const w=this.w;
    const normalized=layerNorm(h,w['head.0.weight'],w['head.0.bias']);
    return linear(normalized,w['head.1.weight'],w['head.1.bias']);
  }
}
const networks=Object.fromEntries(Object.entries(payload.models).map(([k,v])=>[k,new MazeNetwork(k,v.weights)]));
