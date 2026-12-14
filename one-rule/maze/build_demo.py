"""Export the first paired seed into an offline, checkpoint-backed browser experiment."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


HERE = Path(__file__).resolve().parent


def pack_weights(model):
    result = {}
    for name, tensor in model.state_dict().items():
        array = tensor.detach().cpu().numpy().astype("<f4", copy=False)
        result[name] = {"dims": list(array.shape),
                        "values": base64.b64encode(array.tobytes()).decode("ascii")}
    return result


def expected(model, grid, depths):
    import torch
    x = h = model.embed(torch.as_tensor(grid).long()[None])
    rows = {}
    for i in range(max(depths)):
        h = model.step(h, x, i)
        if i + 1 in depths:
            rows[i + 1] = model.read(h)[0].flatten().tolist()
    return rows


def export(fits, seed):
    import torch
    from data import make_maze
    from train import load_model
    torch.set_num_threads(1)
    payload = {"seed": seed, "models": {}, "fixtures": {}}
    refs = {}
    for size in (9, 17):
        maze = make_maze(size, "test", 0)
        payload["fixtures"][size] = {"grid": maze.grid.tolist()}
    for kind, depths in [("tied", [2, 8, 16, 32]), ("untied", [8])]:
        path = fits / f"{seed}-{kind}.pt"
        model = load_model(path, "cpu")
        model.eval()
        payload["models"][kind] = {
            "weights": pack_weights(model),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()
        }
        for size in (9, 17):
            maze = make_maze(size, "test", 0)
            with torch.inference_mode():
                refs.setdefault(size, {})[kind] = expected(model, maze.grid, depths)
    return {"payload": payload, "reference": refs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Fit directory or exported weights/reference JSON")
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--export-data", action="store_true",
                        help="Write weights and PyTorch logits for later page building on a machine with Node.js")
    args = parser.parse_args()
    if args.input.is_dir():
        data = export(args.input, args.seed)
    else:
        data = json.loads(args.input.read_text())
    if args.export_data:
        args.output.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
        return
    payload, refs = data["payload"], data["reference"]
    source = (HERE / "inference.js").read_text()
    compact = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    if not shutil.which("node"):
        raise RuntimeError("Install Node.js to verify the exported model against PyTorch.")
    # The verification invokes the same functions and data embedded in the page.
    script = "const payload=" + compact + ";\n" + source + "\n" + """
const reference = REFERENCE;
let maxError=0;
for(const [size,models] of Object.entries(reference)){
  const grid=payload.fixtures[size].grid.flat();
  for(const [kind,depths] of Object.entries(models)){
    const net=networks[kind], x=net.embed(grid);
    let h=x;
    for(let i=0;i<Math.max(...Object.keys(depths).map(Number));i++){
      h=net.step(h,x,Number(size),i);
      if(!depths[i+1])continue;
      const a=net.read(h), b=depths[i+1];
      if(a.length !== b.length)throw Error('readout shape mismatch');
      for(let j=0;j<a.length;j++){
        const error=Math.abs(a[j]-b[j]);maxError=Math.max(maxError,error);
        if(!Number.isFinite(error) || error>0.0005+0.0001*Math.abs(b[j]) || (a[j]>=0)!==(b[j]>=0))
          throw Error(JSON.stringify({size,kind,block:i+1,cell:j,js:a[j],torch:b[j],error}));
      }
    }
  }
}
console.log(JSON.stringify({max_abs_logit_error:maxError}));
""".replace("REFERENCE", json.dumps(refs, allow_nan=False))
    result = subprocess.run(["node"], input=script, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    print(result.stdout.strip())
    page = (HERE / "demo_template.html").read_text().replace("__PAYLOAD__", compact).replace("__INFERENCE__", source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page)


if __name__ == "__main__":
    main()
