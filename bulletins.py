#!/usr/bin/env python3
"""NTI Listen bulletin builder: latest stories per section -> spoken lead -> one MP3 per (section, language, voice) + manifest.json.
Bumpers (opening, next story, sign-off) are Dr. Ashish Kaul's own recorded voice (bumpers/). Story text is read by open AI voices.
Run: python bulletins.py --langs en,hi --per 5 --out site        Test: NTI_FAKE=1 python bulletins.py --posts-file sample_sections.json --out site_test
"""
import argparse, hashlib, json, os, re, subprocess, sys, tempfile, time, urllib.request
import pipeline as P

SITE = P.SITE
BASE = os.environ.get("NTI_PAGES_BASE", "https://ashishrkauldark.github.io/nti-listen-audio")
HERE = os.path.dirname(os.path.abspath(__file__))
BUMP = os.path.join(HERE, "bumpers") if os.path.isdir(os.path.join(HERE, "bumpers")) else HERE
SECTIONS = {  # slug -> (category id, source language of its stories)
    "top-news": (2608, "en"), "india-matters": (447, "en"), "the-insider": (701, "en"),
    "the-vibe": (713, "en"), "mosaic": (700, "en"), "bharat-bhasha": (1142, "hi"),
}
EN_OPEN = {"top-news": "en_opening.mp3"}  # others use en_sec_<slug>.mp3

def lead(text, limit=900):
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    out = ""
    for p in paras:
        if len(out) + len(p) > limit and out: break
        out += (" " if out else "") + p
        if len(out) >= limit: break
    if len(out) > limit + 250:
        cut = max(out.rfind(c, 0, limit + 250) for c in ".!?।")
        out = out[:cut + 1] if cut > 300 else out
    return out

def fetch(cat, n):
    if P.FAKE: return None
    url = f"{SITE}/wp-json/wp/v2/posts?categories={cat}&per_page={n}&_fields=id,link,title,content"
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "NTI-Listen/1.0"}), timeout=60))

def run(*a): subprocess.run(a, check=True)

def to_wav(src, dst):
    run("ffmpeg", "-y", "-loglevel", "error", "-i", src, "-ac", "1", "-ar", "44100", dst)

def norm(src, dst):  # even loudness (about -16 LUFS), mono 44.1k wav
    run("ffmpeg", "-y", "-loglevel", "error", "-i", src, "-ac", "1", "-ar", "44100", "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", dst)

def dur(path):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path]).decode().strip())

def silence(path, s=0.4):
    run("ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", str(s), path)

DEADLINE = [None]

def story_wav(post, lang, voice, cfg, src, cache):
    pid = str(post["id"])
    title = P.clean(post["title"]["rendered"])
    body = lead(P.clean(post["content"]["rendered"]))
    key = hashlib.sha1((title + body).encode()).hexdigest()[:10]
    out = os.path.join(cache, f"{pid}-{lang}-{voice}-{key}.mp3")
    if os.path.exists(out): return out, title
    if DEADLINE[0] and time.time() > DEADLINE[0]: raise TimeoutError("time budget used")
    parts = P.chunks(title + ". " + body)
    txt = parts if lang == src else P.translate(parts, lang, cfg)
    with tempfile.TemporaryDirectory() as d:
        w = os.path.join(d, "s.wav"); n = os.path.join(d, "n.wav")
        P.speak(txt, lang, cfg, voice, w); norm(w, n)
        run("ffmpeg", "-y", "-loglevel", "error", "-i", n, "-ac", "1", "-c:a", "libmp3lame", "-b:a", "96k", out)
    return out, title

def bump(name):
    p = os.path.join(BUMP, name)
    return p if os.path.exists(p) else None

def build(sec, lang, voice, posts, src, cfg, out_dir, cache):
    stories = []
    short = False
    for post in posts:
        try: stories.append((post,) + story_wav(post, lang, voice, cfg, src, cache))
        except TimeoutError: short = True; break
        except Exception as e: print(f"  story {post['id']} {lang}/{voice} failed: {str(e)[:160]}")
    if not stories or short: return None
    with tempfile.TemporaryDirectory() as d:
        seg, chapters, t = [], [], 0.0
        sil = os.path.join(d, "sil.wav"); silence(sil)
        chime = os.path.join(d, "chime.wav"); to_wav(bump("chime.mp3"), chime)
        def add(path, name):
            nonlocal t
            w = os.path.join(d, f"{len(seg):03d}-{name}.wav"); to_wav(path, w)
            seg.append(w); t += dur(w)
        def gap():
            nonlocal t
            seg.append(sil); t += 0.4
        # opening bumper
        if lang == "en": add(bump(EN_OPEN.get(sec, f"en_sec_{sec}.mp3")) or bump("en_opening.mp3"), "open"); gap()
        elif lang == "hi": add(bump("hi_opening_breaking.mp3" if sec == "top-news" else "hi_opening_general.mp3"), "open"); gap()
        else: add(os.path.join(d, "chime.wav"), "open"); gap()
        for i, (post, path, title) in enumerate(stories):
            if i > 0:
                st = t
                add(os.path.join(d, "chime.wav"), "chime")
                nb = bump("en_next.mp3") if lang == "en" else bump("hi_next.mp3") if lang == "hi" else None
                if nb: add(nb, "next")
                gap()
                chapters.append(dict(title=title, start=round(st, 2), link=post.get("link", SITE)))
            else:
                chapters.append(dict(title=title, start=0.0, link=post.get("link", SITE)))
            w = os.path.join(d, f"{len(seg):03d}-story.wav"); to_wav(path, w); seg.append(w); t += dur(w); gap()
        so = bump("en_signoff.mp3") if lang == "en" else None
        if so: add(so, "signoff")
        else: add(os.path.join(d, "chime.wav"), "end")
        lst = os.path.join(d, "list.txt")
        open(lst, "w").write("".join(f"file '{p}'\n" for p in seg))
        os.makedirs(out_dir, exist_ok=True)
        name = f"{sec}-{lang}-{voice}.mp3"; final = os.path.join(out_dir, name)
        run("ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-ac", "1", "-c:a", "libmp3lame", "-b:a", "64k", final)
        return dict(url=f"{BASE}/bulletins/{name}", duration=round(dur(final), 1), bytes=os.path.getsize(final), chapters=chapters)

def main():
    a = argparse.ArgumentParser()
    a.add_argument("--langs", default="en"); a.add_argument("--voices", default="f,m")
    a.add_argument("--sections", default=",".join(SECTIONS)); a.add_argument("--per", type=int, default=5)
    a.add_argument("--out", default="site"); a.add_argument("--cache", default="story_cache"); a.add_argument("--posts-file"); a.add_argument("--budget", type=int, default=0)
    a = a.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    if a.budget: DEADLINE[0] = time.time() + a.budget * 60
    fake = json.load(open(a.posts_file)) if a.posts_file else None
    man = dict(generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), site=SITE, bulletins={})
    secs = {}
    for sec in a.sections.split(","):
        cat, src = SECTIONS[sec]
        posts = (fake or {}).get(sec) if fake else fetch(cat, a.per)
        if not posts: print("no stories for", sec); continue
        secs[sec] = (src, posts)
    for lang in a.langs.split(","):
        cfg = P.L.get(lang)
        if not cfg or cfg["engine"] == "piper-check": continue
        for sec, (src, posts) in secs.items():
            if src != "en" and lang != src: continue       # non-English section: its own language only
            for v in a.voices.split(","):
                if cfg["engine"] == "kokoro" and v not in cfg["voices"]: continue
                print("building", sec, lang, v, flush=True)
                try:
                    r = build(sec, lang, v, posts[:a.per], src, cfg, os.path.join(a.out, "bulletins"), a.cache)
                except Exception as e:
                    print("FAILED", sec, lang, v, str(e)[:200]); continue
                if r: man["bulletins"].setdefault(sec, {}).setdefault(lang, {})[v] = r
    if not a.posts_file:
        try:   # keep the last good bulletin for anything not rebuilt in this run
            prev = json.load(urllib.request.urlopen(BASE + "/manifest.json", timeout=60))
            for sec, ls in prev.get("bulletins", {}).items():
                for lang, vs in ls.items():
                    for v, r in vs.items():
                        if v in man["bulletins"].get(sec, {}).get(lang, {}): continue
                        dst = os.path.join(a.out, "bulletins", os.path.basename(r["url"]))
                        os.makedirs(os.path.dirname(dst), exist_ok=True)
                        urllib.request.urlretrieve(r["url"], dst)
                        man["bulletins"].setdefault(sec, {}).setdefault(lang, {})[v] = r
                        print("kept previous", os.path.basename(dst))
        except Exception as ex: print("keep-previous skipped:", str(ex)[:120])
    os.makedirs(a.out, exist_ok=True)
    json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), ensure_ascii=False, indent=1)
    open(os.path.join(a.out, "index.html"), "w").write("<!doctype html><title>NTI Listen audio</title><p>Audio files for newstrustindia.com Listen.")
    print("done", sum(len(l) for s in man["bulletins"].values() for l in s.values()), "language groups")
if __name__ == "__main__": main()
