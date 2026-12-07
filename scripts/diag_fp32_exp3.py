import json, math, os, random, time, sys, types
os.environ["HOLOMAMBA_FAST_SMOKE"] = "0"
mpl = types.ModuleType("matplotlib")
mpl.use = lambda *a, **k: None
mpl.pyplot = types.ModuleType("matplotlib.pyplot")
sys.modules["matplotlib"] = mpl
sys.modules["matplotlib.pyplot"] = mpl.pyplot

import torch
import torch.nn.functional as F

from pathlib import Path
import tiktoken

REPO_DIR = Path(__file__).resolve().parent.parent
NB_PATH = REPO_DIR / "notebooks" / "holomamba_research_proof_v3_fixed.ipynb"

enc = tiktoken.get_encoding("gpt2")
FACT_ID = enc.encode_ordinary(".")[0]
QUERY_ID = enc.encode_ordinary("?")[0]

def _build_pools():
    words = [
        "Amber","Cobalt","Quartz","Onyx","Falcon","Cedar","Maple","Birch","Coral","Ivory",
        "Jade","Pearl","Ruby","Topaz","Opal","Garnet","Agate","Beryl","Flint","Slate",
        "Granite","Marble","Basalt","Copper","Silver","Bronze","Nickel","Zinc","Chrome","Argon",
        "Neon","Xenon","Radon","Helium","Carbon","Sulfur","Boron","Silicon","Puma","Tiger",
        "Lion","Panther","Jaguar","Otter","Badger","Beaver","Bison","Moose","Camel","Zebra",
        "Panda","Koala","Lemur","Walrus","Dolphin","Whale","Shark","Salmon","Trout","Perch",
        "Robin","Sparrow","Raven","Heron","Crane","Swan","Eagle","Hawk","Osprey","Pelican",
        "Lotus","Orchid","Tulip","Daisy","Lily","Violet","Iris","Clover","Fern","Moss",
        "Willow","Poplar","Spruce","Cypress","Walnut","Chestnut","Hazel","Almond","Olive","Mango",
        "Peach","Plum","Cherry","Lemon","Melon","Fig","Grape","Berry","Acorn","Pine",
        "Summit","Canyon","Valley","Glacier","Harbor","Island","Lagoon","Meadow","Prairie","Ridge",
        "Delta","Fjord","Cavern","Crater","Dune","Reef","Atoll","Geyser","Basin","Plateau",
        "Comet","Meteor","Nebula","Quasar","Pulsar","Orbit","Zenith","Vertex","Prism","Vector",
        "Matrix","Tensor","Scalar","Photon","Proton","Neutron","Boson","Quark","Lepton","Plasma",
        "Anvil","Anchor","Beacon","Compass","Lantern","Chisel","Hammer","Sickle","Trowel","Spindle",
        "Velvet","Satin","Linen","Cotton","Canvas","Denim","Tweed","Fleece","Silk","Wool",
        "Harp","Flute","Violin","Cello","Trumpet","Bugle","Cymbal","Banjo","Lute","Organ",
        "Castle","Tower","Bridge","Chapel","Temple","Palace","Manor","Cottage","Cabin","Abbey",
        "Helm","Shield","Lance","Dagger","Arrow","Quiver","Saddle","Bridle","Banner","Crest",
        "Aurora","Tempest","Breeze","Monsoon","Blizzard","Thunder","Frost","Mist","Dew","Cloud",
        "Atlas","Apollo","Hermes","Orion","Sirius","Vega","Rigel","Polaris","Titan","Triton",
        "Ceres","Vesta","Pallas","Juno","Oberon","Ariel","Umbriel","Miranda","Phoebe","Janus",
        "Saffron","Ginger","Pepper","Nutmeg","Basil","Thyme","Sage","Mint","Fennel","Cumin",
        "Crimson","Scarlet","Indigo","Azure","Teal","Ochre","Umber","Sepia","Maroon","Cyan",
        "Bravo","Alpha","Tango","Sierra","Lima","Oscar","Victor","Romeo","Kilo","Echo",
        "Hotel","Golf","Juliet","Quebec","Yankee","Zulu","Whiskey","Xray","Uniform","Papa",
        "Carter","Mason","Logan","Lucas","Ethan","Owen","Caleb","Nathan","Isaac","Gavin",
        "Clara","Alice","Grace","Nora","Hazel","Stella","Violet","Elliot","Arthur","Felix",
    ]
    entities, seen = [], set()
    for w in words:
        s = " " + w.strip()
        toks = enc.encode_ordinary(s)
        if len(toks) == 1 and toks[0] not in seen and toks[0] not in (FACT_ID, QUERY_ID):
            seen.add(toks[0])
            entities.append((s, toks[0]))
    if len(entities) < 240:
        for tid in range(1000, 30000):
            if tid in seen or tid in (FACT_ID, QUERY_ID):
                continue
            s = enc.decode([tid])
            if s.startswith(" ") and len(s) >= 5 and s[1:].isalpha() and s[1].isupper():
                entities.append((s, tid))
                seen.add(tid)
                if len(entities) >= 240:
                    break
    codes = []
    for num in range(100, 1000):
        cs = f" {num}"
        toks = enc.encode_ordinary(cs)
        if len(toks) == 1 and toks[0] not in seen:
            codes.append((cs, toks[0]))
            seen.add(toks[0])
            if len(codes) >= 300:
                break
    return entities[:240], codes[:300]

ENTITY_POOL, CODE_POOL = _build_pools()
TRAIN_ENTITIES = ENTITY_POOL[:200]
TEST_ENTITIES_A = ENTITY_POOL[200:220]
TEST_ENTITIES_B = ENTITY_POOL[220:240]

nb = json.loads(open(NB_PATH, encoding="utf-8").read())
ns = {}
c1 = "\n".join(line for line in nb["cells"][1]["source"] if not line.strip().startswith("!pip"))
exec(c1, ns)
c2 = "".join(nb["cells"][2]["source"])
exec(c2, ns)

def make_doc(pairs):
    seq = []
    for (_, e_id), (_, c_id) in pairs:
        seq.extend([FACT_ID, e_id, c_id])
    return seq

DEVICE = ns["DEVICE"]
CONFIG = ns["CONFIG"]
PAIRS_A = [(TEST_ENTITIES_A[i], CODE_POOL[i * 3]) for i in range(CONFIG["cartridge_facts_per_set"])]
PAIRS_B = [(TEST_ENTITIES_B[i], CODE_POOL[100 + i * 3]) for i in range(CONFIG["cartridge_facts_per_set"])]
doc_ids_a = make_doc(PAIRS_A)
doc_ids_b = make_doc(PAIRS_B)
doc_ids_ab = doc_ids_a + doc_ids_b
toks_a = torch.tensor([doc_ids_a], dtype=torch.long, device=DEVICE)
toks_b = torch.tensor([doc_ids_b], dtype=torch.long, device=DEVICE)

@torch.no_grad()
def eval_cart(model, pairs, prefix_ids=None, cart=None):
    model.eval()
    init_states = ns["cartridge_to_initial_states"](cart) if cart is not None else None
    hits, lats = 0, []
    torch.cuda.empty_cache()
    for (_, e_id), (_, c_id) in pairs:
        q_ids = (prefix_ids if prefix_ids is not None else []) + [QUERY_ID, e_id]
        inp = torch.tensor([q_ids], dtype=torch.long, device=DEVICE)
        torch.cuda.synchronize(DEVICE)
        t0 = time.perf_counter()
        logits, _ = model(inp, states=init_states, return_state=False, last_token_only=True)
        torch.cuda.synchronize(DEVICE)
        lats.append((time.perf_counter() - t0) * 1000.0)
        if int(logits[0, -1, :].argmax().item()) == c_id:
            hits += 1
    return round(hits / len(pairs), 4), round(sum(lats) / len(lats), 2)

ns["set_seed"](1337)
m = ns["UnifiedResearchLM"]("D_HoloMamba_Decay", vocab_size=50257, swa_window_size=128).to(DEVICE)
with torch.no_grad():
    m.final_norm.weight.data.fill_(4.0)
    for l in m.layers:
        l.hrr._init_weights()
        l.stream_gate.data.fill_(-1.5)
        l.hrr_scale.data.fill_(1.0)
m.embed.weight.requires_grad_(False)
trainable = [p for p in m.parameters() if p.requires_grad]

base_lr = 3.5e-3
steps = 350
warmup = 25
bs = 4
n_facts = 20
opt = torch.optim.AdamW(trainable, lr=base_lr, weight_decay=0.01)

m.train()
t0 = time.time()
for step in range(1, steps + 1):
    if step <= warmup:
        lr_now = base_lr * (step / warmup)
    else:
        prog = (step - warmup) / (steps - warmup)
        lr_now = base_lr * (0.05 + 0.475 * (1.0 + math.cos(math.pi * prog)))
    for pg in opt.param_groups:
        pg["lr"] = lr_now

    use_merge = (step > steps // 4) and (step % 2 == 0)
    need_n = 2 * n_facts if use_merge else n_facts
    d1_b, d2_b, q_b, t_b = [], [], [], []
    for _ in range(bs):
        e_c = random.sample(TRAIN_ENTITIES, need_n)
        c_c = random.sample(CODE_POOL, need_n)
        pairs = list(zip(e_c, c_c))
        d1_b.append(make_doc(pairs[:n_facts]))
        if use_merge:
            d2_b.append(make_doc(pairs[n_facts:]))
        for (_, qe), (_, tc) in pairs:
            q_b.append([QUERY_ID, qe])
            t_b.append(tc)

    t_d1 = torch.tensor(d1_b, dtype=torch.long, device=DEVICE)
    t_q = torch.tensor(q_b, dtype=torch.long, device=DEVICE)
    t_t = torch.tensor(t_b, dtype=torch.long, device=DEVICE)

    opt.zero_grad(set_to_none=True)
    # Full FP32 (faster for small batch complex ops + zero FP16 GradScaler skips!)
    _, st1 = m(t_d1, return_state=True, last_token_only=True, detach_state=False)
    if use_merge:
        t_d2 = torch.tensor(d2_b, dtype=torch.long, device=DEVICE)
        _, st2 = m(t_d2, return_state=True, last_token_only=True, detach_state=False)
        mem_list = [s1["hrr_state"]["hrr_mem"] + s2["hrr_state"]["hrr_mem"] for s1, s2 in zip(st1, st2)]
    else:
        mem_list = [s1["hrr_state"]["hrr_mem"] for s1 in st1]
    cst = [{"hrr_state": {"hrr_mem": mem.repeat_interleave(need_n, dim=0)}} for mem in mem_list]
    logits, _ = m(t_q, states=cst, last_token_only=True)
    loss = F.cross_entropy(logits[:, -1, :], t_t)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
    opt.step()

    if step in (1, 25, 50, 100, 150, 200, 250, 300, 350):
        acc = (logits[:, -1, :].argmax(-1) == t_t).float().mean().item()
        print(f"[fp32_s1337] step {step:3d}/{steps} (K={need_n}) | lr={lr_now:.2e} | loss={loss.item():.3f} | tr_acc={acc*100:.1f}% | {time.time()-t0:.1f}s", flush=True)

m.eval()
ca = ns["build_holographic_cartridge"](m, toks_a)
cb = ns["build_holographic_cartridge"](m, toks_b)
cab = ns["merge_cartridges"](ca, cb, mode="superpose")
print(f"\n=== UNSEEN EVAL (seed=1337, FP32, Cart={ns['cartridge_size_kb'](ca):.2f} KB) ===")
for lbl, r in [
    ("Zero-Shot", eval_cart(m, PAIRS_A + PAIRS_B)),
    ("In-Context 40", eval_cart(m, PAIRS_A + PAIRS_B, prefix_ids=doc_ids_ab)),
    ("Single Cart A", eval_cart(m, PAIRS_A, cart=ca)),
    ("Single Cart B", eval_cart(m, PAIRS_B, cart=cb)),
    ("Merged A+B", eval_cart(m, PAIRS_A + PAIRS_B, cart=cab)),
]:
    print(f"{lbl:16s}: acc={r[0]*100:5.1f}% | {r[1]:.2f} ms")
