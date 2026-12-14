"""Supplementary Table 2: tokens and run time of the contact-site runs, from the saved run logs.
Reads ~/dataset/159_nagao_llps/runs/final_r{1,2,3}/<image>/report.json (written by the bananaseg command).
Token counts are those reported by the API per image (image model: input, output, thinking; chat model:
per call). Run 1 was made before token logging was added, so tokens come from runs 2 and 3.
Run time = from the start of an image (report.json "started", before the chat-model calls) to the end of its
last image-model request (requests/*_params.json "finished"), for every image of runs 1-3; images were sent
with 4 parallel workers (run_ensemble.sh), runs 2 and 3 at the same time. Cost is not in the logs: it is
read from the billing page. Writes supp_table2.csv next to this script."""
import datetime as dt, glob, json, os
import numpy as np
import pandas as pd

R = os.path.expanduser("~/dataset/159_nagao_llps/runs")
rows, chat = [], []
for run in ("final_r1", "final_r2", "final_r3"):
    for f in sorted(glob.glob(f"{R}/{run}/*/report.json")):
        j = json.load(open(f))
        P = lambda x: dt.datetime.strptime(x, "%Y-%m-%d %H:%M:%S")
        fin = max(P(json.load(open(r))["finished"]) for r in glob.glob(os.path.dirname(f) + "/requests/*_params.json"))
        u = j.get("usage", {}).get("image_model") or {}
        rows.append(dict(run=run, image=os.path.basename(os.path.dirname(f)), started=j["started"],
                         seconds=(fin - P(j["started"])).total_seconds(), img_in=u.get("total_input_tokens"),
                         img_out=u.get("total_output_tokens"), img_think=u.get("total_thought_tokens")))
        for c in j.get("usage", {}).get("chat_calls", []):
            chat.append(dict(run=run, purpose=c.get("purpose"), inp=c.get("prompt_token_count"),
                             out=c.get("candidates_token_count"), think=c.get("thoughts_token_count", 0)))
t, c = pd.DataFrame(rows), pd.DataFrame(chat)
tok = t.dropna(subset=["img_in"])
q = lambda s: "median %.0f (IQR %.0f-%.0f)" % tuple(np.percentile(s, [50, 25, 75]))
n2 = int((pd.Series([len(json.load(open(f)).get("usage", {}).get("chat_calls", []))
                    for f in glob.glob(f"{R}/final_r[23]/*/report.json")]) == 2).sum())
# counts behind the medians (given in the legend, not in the table)
print(f"images with token logs (runs 2 and 3): {len(tok)}; with exactly 2 chat calls: {n2}; timed (runs 1-3): {len(t)}")
out = {
    "image model input tokens per image": q(tok.img_in), "image model output tokens per image": q(tok.img_out),
    "image model thinking tokens per image": q(tok.img_think),
    # chat calls listed per image (2 = helper list + prompt); per-call medians use each call once as logged
    "chat model input tokens per call": q(c.inp), "chat model output tokens per call": q(c.out),
    "chat model thinking tokens per call": q(c.think),
    "run time per image, s (runs 1-3)": q(t.seconds),
}
for k, v in out.items():
    print(f"{k}: {v}")
pd.Series(out).to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "supp_table2.csv"), header=["value"])
