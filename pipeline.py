#!/usr/bin/env python3
"""NTI Listen audio factory: new WordPress story -> translate -> text-to-speech -> MP3 -> manifest.
No voice is recorded or created: only openly licensed, pre-trained text-to-speech models are used.
Run:  python pipeline.py --langs en,hi,fr --voices f,m --limit 5
Test: NTI_FAKE=1 python pipeline.py --posts-file sample.json --langs en,hi,fr   (no models, no network)
"""
import argparse, base64, html, json, os, re, subprocess, sys, tempfile, urllib.request
SITE = os.environ.get("NTI_SITE", "https://newstrustindia.com")
OUT = os.environ.get("NTI_OUT", "audio_out")
FAKE = os.environ.get("NTI_FAKE") == "1"

# lang -> engine settings. IndicTrans2 / Opus-MT translate; Kokoro / Indic Parler / Kashmiri model speak.
L = {
 "en": dict(engine="kokoro", k="b", voices={"f": "bf_emma", "m": "bm_george"}),
 "hi": dict(engine="kokoro", k="h", voices={"f": "hf_alpha", "m": "hm_omega"}, it2="hin_Deva"),
 "fr": dict(engine="kokoro", k="f", voices={"f": "ff_siwis"}, opus="Helsinki-NLP/opus-mt-en-fr"),
 "zh": dict(engine="kokoro", k="z", voices={"f": "zf_xiaoxiao", "m": "zm_yunjian"}, opus="Helsinki-NLP/opus-mt-en-zh"),
 "de": dict(engine="piper-check", voices={}, opus="Helsinki-NLP/opus-mt-en-de"),  # voice licence to be verified
 "bn": dict(engine="parler", it2="ben_Beng"), "ta": dict(engine="parler", it2="tam_Taml"),
 "te": dict(engine="parler", it2="tel_Telu"), "mr": dict(engine="parler", it2="mar_Deva"),
 "gu": dict(engine="parler", it2="guj_Gujr"), "kn": dict(engine="parler", it2="kan_Knda"),
 "ml": dict(engine="parler", it2="mal_Mlym"), "or": dict(engine="parler", it2="ory_Orya"),
 "as": dict(engine="parler", it2="asm_Beng"), "ur": dict(engine="parler", it2="urd_Arab"),
 "pa": dict(engine="parler", it2="pan_Guru"),   # Parler: unofficial support, test
 "ks": dict(engine="kashmiri", it2="kas_Arab"), # Bolbosh / Parler unofficial, beta, test
}

def clean(raw):
    t = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
    t = re.sub(r"</(p|h\d|li|div)>", "\n", t, flags=re.I)
    t = html.unescape(re.sub(r"<[^>]+>", " ", t))
    return re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n", t)).strip()

def chunks(text, n=280):
    out, cur = [], ""
    for s in re.split(r"(?<=[.!?।۔。！？])\s+|\n", text):
        s = s.strip()
        if not s: continue
        if len(cur) + len(s) + 1 > n and cur: out.append(cur); cur = s
        else: cur = (cur + " " + s).strip()
    return out + ([cur] if cur else [])

def source_lang(text):
    dev = len(re.findall(r"[ऀ-ॿ]", text))
    return "hi" if dev > 0.3 * max(len(text), 1) else "en"

def translate(parts, lang, cfg):
    if FAKE: return [f"[{lang}] {p}" for p in parts]
    if "it2" in cfg:   # IndicTrans2 via AI4Bharat toolkit (licence + load code in Phase 1 run)
        return indictrans2(parts, cfg["it2"])
    return opus(parts, cfg["opus"])

def speak(parts, lang, cfg, gender, wav):
    if FAKE:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"sine=f=220:d={max(1, len(parts))}", wav], check=True); return
    ENGINES[cfg["engine"]](parts, lang, cfg, gender, wav)

def mp3(wav, path):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-ac", "1", "-codec:a", "libmp3lame", "-b:a", "48k", path], check=True)

def upload(path, name):
    u, p = os.environ.get("WP_USER"), os.environ.get("WP_APP_PASSWORD")
    if FAKE or not (u and p): return f"{SITE}/wp-content/uploads/nti-audio/{name}"
    req = urllib.request.Request(f"{SITE}/wp-json/wp/v2/media", data=open(path, "rb").read(), method="POST", headers={
        "Authorization": "Basic " + base64.b64encode(f"{u}:{p}".encode()).decode(),
        "Content-Disposition": f'attachment; filename="{name}"', "Content-Type": "audio/mpeg"})
    return json.load(urllib.request.urlopen(req, timeout=120))["source_url"]

import functools
@functools.lru_cache(maxsize=None)
def _kpipe(code):
    from kokoro import KPipeline; return KPipeline(lang_code=code)

def kokoro(parts, lang, cfg, g, wav):
    import numpy as np, soundfile as sf
    p, au = _kpipe(cfg["k"]), []
    for t in parts:
        for _, _, a in p(t, voice=cfg["voices"][g]): au.append(a)
    sf.write(wav, np.concatenate(au), 24000)

@functools.lru_cache(maxsize=1)
def _parler():
    import torch
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer
    m = ParlerTTSForConditionalGeneration.from_pretrained("ai4bharat/indic-parler-tts", token=os.environ.get("HF_TOKEN"))
    return m, AutoTokenizer.from_pretrained("ai4bharat/indic-parler-tts"), AutoTokenizer.from_pretrained(m.config.text_encoder._name_or_path)

def parler(parts, lang, cfg, g, wav):
    import numpy as np, soundfile as sf
    m, tp, td = _parler()
    desc = f"A {'female' if g == 'f' else 'male'} speaker delivers a clear, steady news-reading voice at a moderate pace, with very clear audio."
    au = []
    for t in parts:
        out = m.generate(input_ids=td(desc, return_tensors="pt").input_ids, prompt_input_ids=tp(t, return_tensors="pt").input_ids)
        au.append(out.cpu().numpy().squeeze())
    sf.write(wav, np.concatenate(au), m.config.sampling_rate)

ENGINES = {"kokoro": kokoro, "parler": parler, "kashmiri": parler}  # Kashmiri: Parler unofficial; Bolbosh compared in test

@functools.lru_cache(maxsize=1)
def _it2():
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    n = "ai4bharat/indictrans2-en-indic-dist-200M"
    return AutoTokenizer.from_pretrained(n, trust_remote_code=True), AutoModelForSeq2SeqLM.from_pretrained(n, trust_remote_code=True)

def indictrans2(parts, tgt):
    from IndicTransToolkit.processor import IndicProcessor
    tok, m = _it2(); ip = IndicProcessor(inference=True)
    b = ip.preprocess_batch(parts, src_lang="eng_Latn", tgt_lang=tgt)
    res = []
    for i in range(0, len(b), 8):
        x = tok(b[i:i+8], padding=True, truncation=True, max_length=256, return_tensors="pt")
        o = m.generate(**x, num_beams=4, max_length=256)
        res += ip.postprocess_batch(tok.batch_decode(o, skip_special_tokens=True), lang=tgt)
    return res

def opus(parts, name):
    from transformers import MarianMTModel, MarianTokenizer
    tk, m = MarianTokenizer.from_pretrained(name), MarianMTModel.from_pretrained(name)
    res = []
    for i in range(0, len(parts), 8):
        x = tk(parts[i:i+8], return_tensors="pt", padding=True, truncation=True)
        res += tk.batch_decode(m.generate(**x), skip_special_tokens=True)
    return res

def main():
    a = argparse.ArgumentParser()
    a.add_argument("--langs", default="en,hi"); a.add_argument("--voices", default="f,m")
    a.add_argument("--limit", type=int, default=5); a.add_argument("--posts-file")
    a = a.parse_args()
    posts = json.load(open(a.posts_file)) if a.posts_file else json.load(urllib.request.urlopen(
        f"{SITE}/wp-json/wp/v2/posts?per_page={a.limit}&_fields=id,link,title,content", timeout=60))
    os.makedirs(OUT, exist_ok=True)
    mf_path = os.path.join(OUT, "manifest.json")
    mf = json.load(open(mf_path)) if os.path.exists(mf_path) else {}
    for post in posts:
        pid = str(post["id"])
        body = clean(post["title"]["rendered"]) + ".\n" + clean(post["content"]["rendered"])
        src = source_lang(body); parts = chunks(body)
        for lang in a.langs.split(","):
            cfg = L.get(lang)
            if not cfg: print("skip unknown language", lang); continue
            if src != "en" and lang != src: continue  # non-English story: voice it in its own language only
            for g in a.voices.split(","):
                if cfg["engine"] == "kokoro" and g not in cfg["voices"]: continue
                if cfg["engine"] == "piper-check": continue
                if g in mf.get(pid, {}).get(lang, {}): continue  # already made
                try: txt = parts if lang == src else translate(parts, lang, cfg)
                except Exception as e: print(f"TRANSLATE FAILED {pid} {lang}: {str(e)[:200]}"); break
                with tempfile.TemporaryDirectory() as d:
                    wav, out = os.path.join(d, "a.wav"), os.path.join(d, "a.mp3")
                    try: speak(txt, lang, cfg, g, wav); mp3(wav, out)
                    except Exception as e: print(f"FAILED {pid} {lang}/{g}: {e}"); continue
                    name = f"{pid}-{lang}-{g}.mp3"
                    import shutil; shutil.copy(out, os.path.join(OUT, name))
                    mf.setdefault(pid, {}).setdefault(lang, {})[g] = dict(url=upload(out, name), bytes=os.path.getsize(out))
                print("made", pid, lang, g)
    json.dump(mf, open(mf_path, "w"), ensure_ascii=False, indent=1)

if __name__ == "__main__": main()
