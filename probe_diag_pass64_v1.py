"""Read-only diagnostic probe for Dissolve step-13456 — diag_pass64_v1.

WHY THIS EXISTS: Phase A v6 (Colab, 2026-12-10) returned NO-TRAIN:
P-A1a 0/100, P-A1b 10/100, P-A2 mean Delta -0.178. Greedy generation
cannot initiate a successor chain and cannot produce a correct first
equation. That kills gradient training on this checkpoint per the
contract — but it does NOT answer whether the capability exists
ANYWHERE in the model's distribution. If Pass@16 > 0, the correct
answer is reachable by sampling, which means RL / rejection sampling
is not mathematically dead (a reward signal exists to amplify). If
every Pass@16 is 0, sampling cannot find it either and the branch is
dead on every axis the contract left open.

READ-ONLY GUARANTEES:
- No training, no checkpoint writes, no changes to existing files.
- The base checkpoint is loaded with torch.load only; its step (13456),
  tensor count (291) and embedding shape are asserted by load_model.
  Base size is asserted (7,229,379,000 B) before loading.
- No network, no Drive mount. The first print happens before any
  heavy import. Model path is a CLI argument (--base).

THREE DIAGNOSTICS (all on step-13456, greedy/sampling via the v6
production paths):
1. Successor Pass@16: 50 balanced one-digit successor items (a in
   0-8, P-A1a wordings, seed 73), T=1.0, top_p 0.95, fixed seed,
   16 samples per item. Pass@16 = fraction of items with >= 1 correct
   sample; mean correct-sample rate also reported. Scored with the
   v6 production scorer (Final's first number == a+1).
2. Fresh-sum Pass@16: the first 50 items of the v6 P-A2 fresh set
   (unseen operand combinations only, gate + pilot excluded), same
   T=1.0 / top_p 0.95 / 16 samples. Scored with the v6 production
   scorer (Final's first number == res).
3. Prompt-seeded initiation (greedy, T=0): 50 successor items (seed
   75) where the prompt already contains the chain started, via the
   v6 production greedy path (generate_cached_greedy). Score: the
   first number the model emits after the prompt == a+2.

DIAG-3 PROMPT DESIGN (recorded, because the naive cut is wrong):
The seeded prompt is the STRICT CANONICAL PREFIX of the verbalized
text for the problem "What is {a} plus 2?", cut mid-Sequence:
  Question:What is {a} plus 2?
  <dissolve_think>
  Plan:Add {a} and 2 by counting up.
  Steps:Count up from {a}:{a} plus 1 equals {a+1},{a+1} plus 1 equals {a+2};Sequence:{a},{a+1},
so the next number the model must emit is {a+2} (the canonical
continuation is "{a+2} equals {a+2}..."). The self-test verifies
this prefix property against verbalized_text for every a.
The alternative — cutting after the FIRST equation only — would make
the next number {a+1}, not {a+2}, so it cannot test continuation to
the successor. And cutting the a+1 problem's text at "Sequence:{a},
{a+1}," would make the next number {a+1} again (" equals {a+1}").
Only the a+2 prefix makes "next emitted number == a+2" the correct
test. The question is fixed to "What is {a} plus 2?" for all 50
items (the variable under test is a, not wording).

SAMPLER (differs from train_rloo_v50.sample_next — recorded):
t5.sample_next hardcodes T=0.7 and top_k=20 then top_p 0.95. This
probe needs T=1.0, top_p 0.95, NO top_k, so it implements its own
sample_next_t1 (same support: 16k slice, {0,2,4} masked, <unk> id 1
unmasked; same nucleus rule: keep tokens while cumsum - prob <= 0.95,
so top-1 is always kept). Module globals are NOT mutated. Sampling
uses one CPU torch.Generator seeded once (SEED_SAMPLE); batches run
in a fixed order, so the run is deterministic given the seed.
Diag-3 greedy uses t5.generate_cached_greedy (the v6 production
greedy path, single-sequence). No model.eval() call — exactly like
v6, so greedy results stay comparable to the v6 P-A1a numbers.

GENERATIONS AND GPU TIME (T4 estimate):
- Diag 1: 50 x 16 = 800 sampled generations.
- Diag 2: 50 x 16 = 800 sampled generations.
- Diag 3: 50 greedy generations (single-sequence, ~3-4 s each).
- Total 1650 generations. Sampled runs are batched (32 rows/batch,
  grouped by prompt token length — the model has no attention mask,
  so rows in a batch must share a length): 1600 rows in ~50-60
  batches (length groups chunk separately) at ~5-10 s each = ~5-10 min. Greedy ~3 min. Model load
  ~2-3 min. TOTAL ~10-20 min on a T4, plus setup/download.

DECISION: SIGNAL if Pass@16 > 0 on successor OR fresh sums (RL /
rejection sampling is not mathematically dead); NO-SIGNAL if every
Pass@16 is 0. The prompt-seeded fraction is reported alongside and
does NOT enter the decision — it diagnoses WHERE the failure sits
(initiation vs carrying).

SELF-TEST LESSON (2026-12-07, v5 copy_idx bug): the self-test calls
the production functions — build_diag1_items / build_diag2_items /
build_diag3_items / build_seeded_prompt / sample_next_t1 /
build_sample_rows / pass_at_k_stats / decide_diag / score functions
— not copies of their logic. It runs on CPU with the real tokenizer
and a tiny fake-logits sampler check; it never loads the model.
"""
import argparse
import json
import math
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import probe_phaseA_v6 as v6

SEED_DIAG1 = 73
SEED_DIAG2 = 74          # recorded; diag-2 takes the first 50 of the
                         # deterministic v6 fresh set (seed 72), so the
                         # subset is fixed without an extra shuffle.
SEED_DIAG3 = 75
SEED_SAMPLE = 1234
N_ITEMS = 50
N_SAMPLES = 16
TEMP = 1.0
TOP_P = 0.95
BATCH_ROWS = 32
MAX_NEW = 150
END_ID = 3
BASE_STEP = 13456
BASE_SIZE = 7229379000
BASE_MD5 = '2d578da5eec1b820d87da10fa7f9beb9'

PA1A_WORDINGS = v6.PA1A_WORDINGS


# ---------------------------------------------------------------- items
def build_diag1_items(seed=SEED_DIAG1):
    """50 successor-generation items: a in 0-8, 5 each plus 5 extra
    drawn via the seeded rng, 3 P-A1a wordings randomized, order
    shuffled. Deterministic given the seed. Same builder pattern as
    v6 build_pa1a_items (100 -> 50)."""
    rng = random.Random(seed)
    counts = {a: 5 for a in range(9)}
    for _ in range(5):
        counts[rng.choice(range(9))] += 1
    items = []
    for a in range(9):
        for _ in range(counts[a]):
            w = rng.choice(PA1A_WORDINGS)
            items.append({'a': a, 'q': w.format(a=a)})
    rng.shuffle(items)
    return items


def build_diag2_items():
    """First 50 items of the v6 P-A2 fresh set (build_pa2_items,
    seed 72): unseen operand combinations only — gate pairs
    (ADD_EXCL / SUB_EXCL / MUL_GATE) and all 100 pilot pairs
    excluded, copy-safe, deterministic. Reusing the production
    builder instead of re-deriving the pools (no new exclusion
    logic to get wrong)."""
    fresh, _trained = v6.build_pa2_items()
    return fresh[:N_ITEMS]


def build_seeded_prompt(a, q):
    """Strict canonical prefix of the verbalized text for the problem
    'What is {a} plus 2?', cut mid-Sequence after '{a},{a+1},'.
    The canonical continuation starts with '{a+2}' — see the
    module docstring for why the a+2 prefix (not a+1, not
    first-equation-only) is the only cut whose next number is a+2."""
    return (f"Question:{q}\n<dissolve_think>\nPlan:Add {a} and 2 by counting up.\n"
            f"Steps:Count up from {a}:{a} plus 1 equals {a+1},"
            f"{a+1} plus 1 equals {a+2};Sequence:{a},{a+1},")


def build_diag3_items(seed=SEED_DIAG3):
    """50 prompt-seeded successor items: a in 0-8, 5 each plus 5
    extra (same balance scheme as diag-1), fixed question
    'What is {a} plus 2?' (the variable under test is a, not
    wording), prompt = build_seeded_prompt(a, q)."""
    rng = random.Random(seed)
    counts = {a: 5 for a in range(9)}
    for _ in range(5):
        counts[rng.choice(range(9))] += 1
    items = []
    for a in range(9):
        for _ in range(counts[a]):
            q = f"What is {a} plus 2?"
            items.append({'a': a, 'q': q,
                          'seeded_prompt': build_seeded_prompt(a, q)})
    rng.shuffle(items)
    return items


# ---------------------------------------------------------------- diag-3 scoring
def extract_first_number(text):
    """First integer in a continuation string, or None. Used for
    diag-3: the continuation starts right after 'Sequence:{a},
    {a+1},' so the first number it emits is the sequence
    continuation (or None if it ends immediately)."""
    m = re.search(r'\d+', text)
    if m:
        return int(m.group(0))
    return None


def score_seeded_greedy(cont, target):
    """True iff the first number in the greedy continuation is the
    target (a+2). This is the production diag-3 scorer (the
    self-test calls it on fake continuations)."""
    first = extract_first_number(cont)
    if first is None:
        return False
    return first == target


# ---------------------------------------------------------------- sampler
def sample_next_t1(logits_last, gen):
    """Sample one token per row from (B, 64000) bf16 logits at
    temperature 1.0, top_p 0.95 nucleus, NO top_k. Same support as
    t5.sample_next (16k slice, {0,2,4} masked, <unk> id 1 unmasked)
    and the same nucleus rule (keep while cumsum - prob <= top_p,
    so the top-1 token is always kept) — but T=1.0 means the logits
    are used unscaled, and there is no top_k=20 pre-truncation.
    Module globals are not touched. `gen` is a seeded CPU
    torch.Generator (deterministic given the seed and batch order)."""
    import torch
    l = logits_last[:, :16000].float()
    for mid in (0, 2, 4):
        l[:, mid] = float('-inf')
    probs = torch.softmax(l, dim=-1)
    s_probs, s_idx = torch.sort(probs, descending=True, dim=-1)
    cumsum = torch.cumsum(s_probs, dim=-1)
    keep = (cumsum - s_probs) <= TOP_P
    s_probs = s_probs.masked_fill(~keep, 0.0)
    s_probs = s_probs / s_probs.sum(dim=-1, keepdim=True)
    sampled = torch.multinomial(s_probs.cpu(), 1, generator=gen).squeeze(1)
    return s_idx.gather(1, sampled[:, None].to(s_idx.device)).squeeze(1)


# ---------------------------------------------------------------- batched sampling
def build_sample_rows(prompts, n_per_prompt, tok, batch_rows=BATCH_ROWS):
    """Group (prompt, sample) rows by EXACT prompt token length (the
    model has no attention mask, so rows in a batch must share a
    length), expand each prompt to n_per_prompt rows, chunk into
    batches of at most batch_rows. Returns a list of batches; each
    batch is a list of (prompt_idx, sample_idx, ids). Deterministic
    given the prompts (length groups in ascending order). Pure
    function — the self-test exercises it on CPU without the model."""
    by_len = {}
    for pi, p in enumerate(prompts):
        ids = tok.encode(p['gen_prompt']).ids
        by_len.setdefault(len(ids), []).append((pi, ids))
    batches = []
    for ln in sorted(by_len):
        rows = []
        for (pi, ids) in by_len[ln]:
            for s in range(n_per_prompt):
                rows.append((pi, s, ids))
        for i in range(0, len(rows), batch_rows):
            batches.append(rows[i:i + batch_rows])
    return batches


def generate_batch_sampled(model, tok, batch, gen, max_new=MAX_NEW):
    """One cached-path sampled batch. `batch` is a list of
    (prompt_idx, sample_idx, ids), all the same token length.
    Mirrors t5.generate_batch's decode loop (prefill via
    forward_cached, one token per step, finished rows fed 0, stop
    at END_ID) but with sample_next_t1 (T=1.0, top_p 0.95, no
    top_k). Returns list of dicts in batch order:
    {prompt_idx, sample_idx, gen, truncated}."""
    import torch
    B = len(batch)
    T = len(batch[0][2])
    assert all(len(r[2]) == T for r in batch), 'BATCH_LENGTH_MISMATCH'
    with torch.no_grad():
        logits, past = model.forward_cached(
            torch.tensor([r[2] for r in batch], device='cuda'))
        cur_len = T
        gen_ids = [[] for _ in range(B)]
        finished = [False] * B
        for _step in range(max_new):
            nxt = sample_next_t1(logits[:, -1, :], gen)
            nxt_list = nxt.tolist()
            for i in range(B):
                if finished[i]:
                    continue
                gen_ids[i].append(nxt_list[i])
                if nxt_list[i] == END_ID:
                    finished[i] = True
            if all(finished):
                break
            feed = torch.tensor(
                [[nxt_list[i] if not finished[i] else 0] for i in range(B)],
                device='cuda')
            logits, past = model.forward_cached(feed, past, start_pos=cur_len)
            cur_len += 1
        del logits, past
    out = []
    for i, (pi, si, _ids) in enumerate(batch):
        gids = gen_ids[i]
        truncated = END_ID not in gids
        if not truncated:
            gids = gids[:gids.index(END_ID) + 1]
        out.append({'prompt_idx': pi, 'sample_idx': si,
                    'gen': tok.decode(gids, skip_special_tokens=False),
                    'truncated': truncated})
    return out


# ---------------------------------------------------------------- aggregation
def pass_at_k_stats(n_correct_list, k=N_SAMPLES):
    """Pass@k and mean correct-sample rate from a per-item list of
    correct-sample counts. Pass@k = fraction of items with >= 1
    correct sample; mean rate = mean(n_correct / k). Pure function
    (self-test checks it on known lists)."""
    n = len(n_correct_list)
    assert n > 0, 'pass_at_k_stats: empty list'
    assert all(0 <= c <= k for c in n_correct_list), 'correct count out of range'
    n_pass = sum(1 for c in n_correct_list if c >= 1)
    return {'n': n, 'k': k, 'pass_at_k': n_pass / n,
            'n_pass': n_pass,
            'mean_correct_rate': sum(c / k for c in n_correct_list) / n}


def decide_diag(pass1, pass2):
    """Pre-committed decision for this probe. SIGNAL if Pass@16 > 0
    on successor OR fresh sums (RL / rejection sampling is not
    mathematically dead — a reward signal exists to amplify).
    NO-SIGNAL if every Pass@16 is 0. The prompt-seeded fraction
    does NOT enter the decision (it diagnoses where the failure
    sits, it is not a capability bar)."""
    if pass1 > 0 or pass2 > 0:
        why = []
        if pass1 > 0:
            why.append(f'successor Pass@16 {pass1:.2f} > 0')
        if pass2 > 0:
            why.append(f'fresh-sum Pass@16 {pass2:.2f} > 0')
        return 'SIGNAL', '; '.join(why)
    return 'NO-SIGNAL', 'successor Pass@16 0 and fresh-sum Pass@16 0'


# ---------------------------------------------------------------- runners
def run_sampled(model, tok, items, target_of, gen, batch_rows=BATCH_ROWS):
    """Sampled diagnostic shared by diag-1 and diag-2: 16 samples
    per item at T=1.0 / top_p 0.95, scored with the v6 production
    scorer (Final's first number == target). Returns per-item
    results with n_correct / pass / correct_rate and the full
    (truncated) generations for audit."""
    prompts = [{'gen_prompt': f"Question:{it['q']}\n"} for it in items]
    batches = build_sample_rows(prompts, N_SAMPLES, tok, batch_rows)
    results = [{'item': it, 'firsts': [], 'gens': [], 'truncated': []}
               for it in items]
    for b in batches:
        for o in generate_batch_sampled(model, tok, b, gen):
            r = results[o['prompt_idx']]
            r['firsts'].append(v6.extract_final_number(o['gen']))
            r['gens'].append(o['gen'][:400])
            r['truncated'].append(bool(o['truncated']))
    for r in results:
        target = target_of(r['item'])
        r['target'] = target
        r['n_correct'] = sum(1 for f in r['firsts']
                             if f is not None and f == target)
        r['pass'] = r['n_correct'] >= 1
        r['correct_rate'] = r['n_correct'] / N_SAMPLES
    return results


def run_diag3_greedy(model, tok, items):
    """Prompt-seeded initiation, greedy, via the v6 production
    greedy path (t5.generate_cached_greedy, single-sequence,
    max 150). Score: first number in the continuation == a+2."""
    import train_rloo_v50 as t5
    results = []
    for it in items:
        gen, trunc = t5.generate_cached_greedy(model, tok,
                                               it['seeded_prompt'], MAX_NEW)
        first = extract_first_number(gen)
        correct = score_seeded_greedy(gen, it['a'] + 2)
        results.append({'a': it['a'], 'q': it['q'],
                        'seeded_prompt': it['seeded_prompt'],
                        'first': first, 'correct': bool(correct),
                        'gen': gen[:400], 'truncated': bool(trunc)})
    return results


# ---------------------------------------------------------------- paths
def resolve_paths(workdir, base, tok_path, cfg_path):
    """Resolve model / tokenizer / config paths. --base defaults to
    workdir/midtrain-13456.pt. Tokenizer and config live in
    workdir/medium-3b/ in this workspace (the v6 Colab layout had
    them in the workdir root — accept both, root first)."""
    if base is None:
        base = os.path.join(workdir, 'midtrain-13456.pt')
    if tok_path is None:
        cand = os.path.join(workdir, 'tokenizer_medium_gutenberg.json')
        if not os.path.exists(cand):
            cand = os.path.join(workdir, 'medium-3b',
                                'tokenizer_medium_gutenberg.json')
        tok_path = cand
    if cfg_path is None:
        cand = os.path.join(workdir, 'dissolve_medium_config.json')
        if not os.path.exists(cand):
            cand = os.path.join(workdir, 'medium-3b',
                                'dissolve_medium_config.json')
        cfg_path = cand
    return base, tok_path, cfg_path


# ---------------------------------------------------------------- self-test
def self_test():
    """CPU logic test (real tokenizer, no GPU, no 7 GB checkpoint,
    no network). EVERY check calls the production code — the
    2026-12-07 lesson (v5's copy_idx bug passed because the
    self-test only did inline math)."""
    import torch
    from tokenizers import Tokenizer
    base_d, tok_path, cfg_path = resolve_paths(HERE, None, None, None)
    assert os.path.exists(tok_path), f'TOK_MISSING {tok_path}'
    tok = Tokenizer.from_file(tok_path)
    assert tok.get_vocab_size() == 16000, 'TOK_VOCAB_NOT_16000'
    # 1. Tokenizer audit facts (must match tokenizer_audit_v6_results.txt).
    assert tok.encode('+').ids == [1], f"+ {tok.encode('+').ids}"
    assert tok.encode('=').ids == [1], f"= {tok.encode('=').ids}"
    print('TOKENS_OK +=[1] ==[1] vocab 16000')
    # 2. Diag-1 items: 50, a 0-8, 5 each + 5 extra, deterministic,
    # all 3 P-A1a wordings used, no <unk> in any prompt.
    d1a = build_diag1_items()
    d1b = build_diag1_items()
    assert d1a == d1b, 'diag1 items not deterministic'
    assert len(d1a) == 50
    counts = {a: sum(1 for i in d1a if i['a'] == a) for a in range(9)}
    assert sum(counts.values()) == 50 and all(5 <= c <= 10 for c in counts.values()), \
        f'diag1 counts {counts}'
    for w in PA1A_WORDINGS:
        n_w = sum(1 for i in d1a if i['q'] in
                  [w.format(a=a) for a in range(9)])
        assert n_w >= 5, f'diag1 wording {w!r} used only {n_w}x'
    for it in d1a:
        ids = tok.encode(f"Question:{it['q']}\n").ids
        assert 1 not in ids, f"<unk> in diag1 prompt {it['q']!r}"
    print(f'DIAG1_ITEMS_OK 50 (a 0-8, counts {sorted(counts.values())}), deterministic, 3 wordings, 0 <unk>')
    # 3. Diag-2 items: 50, a subset of the v6 fresh set, unique
    # pairs, targets correct, no +/= in any question, no <unk>.
    d2 = build_diag2_items()
    fresh, _trained = v6.build_pa2_items()
    assert len(d2) == 50
    assert d2 == fresh[:50], 'diag2 is not the first 50 of the v6 fresh set'
    assert len({(i['op'], i['a'], i['b']) for i in d2}) == 50, 'diag2 duplicates'
    import train_rloo_v50 as t5
    pilot_pairs = set()
    for r in [json.loads(l) for l in
              open(os.path.join(HERE, 'cpt_atomic_100_v51.jsonl')) if l.strip()]:
        pilot_pairs.add((r['op'], r['a'], r['b']))
    for i in d2:
        manual = {'add': i['a'] + i['b'], 'sub': i['a'] - i['b'],
                  'mul': i['a'] * i['b']}[i['op']]
        assert v6.result_of(i['op'], i['a'], i['b']) == manual, \
            f'diag2 result_of mismatch {i}'
        assert (i['op'], i['a'], i['b']) not in pilot_pairs, f'diag2 overlaps pilot {i}'
        assert '+' not in i['q'] and '=' not in i['q'], f"symbol leak {i['q']!r}"
        ids = tok.encode(f"Question:{i['q']}\n").ids
        assert 1 not in ids, f"<unk> in diag2 prompt {i['q']!r}"
        if i['op'] == 'add':
            assert (i['a'], i['b']) not in t5.ADD_EXCL, f'gate pair {i}'
        if i['op'] == 'sub':
            assert (i['a'], i['b']) not in t5.SUB_EXCL, f'gate pair {i}'
        if i['op'] == 'mul':
            assert (i['a'], i['b']) not in v6.MUL_GATE, f'gate pair {i}'
    ops = {op: sum(1 for i in d2 if i['op'] == op) for op in ('add', 'sub', 'mul')}
    print(f'DIAG2_ITEMS_OK 50 (subset of v6 fresh, {ops}), unique, gate+pilot clean, 0 <unk>')
    # 4. Diag-3 items: 50, balanced, deterministic; every seeded
    # prompt is a STRICT PREFIX of the canonical verbalized text for
    # (a + 2) and the canonical continuation starts with str(a+2);
    # no +/= anywhere; no <unk>.
    d3a = build_diag3_items()
    d3b = build_diag3_items()
    assert d3a == d3b, 'diag3 items not deterministic'
    assert len(d3a) == 50
    counts3 = {a: sum(1 for i in d3a if i['a'] == a) for a in range(9)}
    assert sum(counts3.values()) == 50 and all(5 <= c <= 10 for c in counts3.values()), \
        f'diag3 counts {counts3}'
    for it in d3a:
        a, q, p = it['a'], it['q'], it['seeded_prompt']
        assert q == f"What is {a} plus 2?", f'diag3 q {q!r}'
        assert '+' not in p and '=' not in p, f'symbol leak in seeded prompt {p!r}'
        assert p.endswith(f"Sequence:{a},{a+1},"), f'seeded prompt tail {p!r}'
        assert 1 not in tok.encode(p).ids, f'<unk> in seeded prompt {p!r}'
        canon = v6.verbalized_text('add', a, 2, q)
        assert canon.startswith(p), f'seeded prompt is not a canonical prefix for a={a}'
        assert canon[len(p):].startswith(str(a + 2)), \
            f'canonical continuation after prefix is not {a+2} for a={a}: {canon[len(p):][:20]!r}'
        # The naive cuts would fail this: a+1 text ends " equals {a+1}"
        # and first-equation-only cut starts with "{a+1} plus 1".
    print('DIAG3_ITEMS_OK 50, balanced, deterministic; every seeded prompt is a strict canonical prefix of (a+2) whose next number is a+2')
    # 5. Scoring: the REAL v6 scorer on fake generations, plus the
    # REAL diag-3 scorer on fake continuations.
    def _gen(final):
        return (f'<dissolve_think>\nPlan:Add 7 and 1 by counting up.\n'
                f'Steps:Count up from 7:7 plus 1 equals 8;Sequence:7,8 equals 8\n'
                f'Check:Steps end at 8, so Final is 8.\n</dissolve_think>\n'
                f'Final:{final}\n<dissolve_end>')
    assert v6.score_successor_gen(_gen('8'), 8) is True
    assert v6.score_successor_gen(_gen('9'), 8) is False
    assert v6.score_successor_gen(_gen('Yes'), 8) is False
    assert v6.score_successor_gen('no Final line here', 8) is False
    assert extract_first_number('9 equals 9') == 9
    assert extract_first_number(' 10,11 equals 11') == 10
    assert extract_first_number(' equals 8') == 8
    assert extract_first_number('') is None
    assert extract_first_number('<dissolve_end>') is None
    assert score_seeded_greedy('9 equals 9', 9) is True
    assert score_seeded_greedy('8 equals 8', 9) is False
    assert score_seeded_greedy('', 9) is False
    assert score_seeded_greedy('9,10 equals 10', 9) is True
    print('SCORING_OK v6 successor scorer + diag-3 first-number scorer on fake generations/continuations')
    # 6. Sampler: the REAL sample_next_t1 on CPU fake logits.
    # 6a. Masked ids {0,2,4} are never sampled even with the
    # largest logits.
    g = torch.Generator(device='cpu').manual_seed(0)
    logits = torch.zeros(2, 64000)
    logits[:, 0] = 100.0
    logits[:, 2] = 100.0
    logits[:, 4] = 100.0
    for _ in range(200):
        s = sample_next_t1(logits, g)
        assert not any(int(x) in (0, 2, 4) for x in s.tolist()), f'masked id sampled {s.tolist()}'
    # 6b. Top-p truncation: a 0.99 spike keeps only the top token.
    logits2 = torch.full((1, 64000), -10.0)
    logits2[0, 500] = 10.0
    g = torch.Generator(device='cpu').manual_seed(1)
    for _ in range(200):
        s = sample_next_t1(logits2, g)
        assert int(s.item()) == 500, f'top_p leak: sampled {int(s.item())}'
    # 6c. Temperature 1.0: empirical frequencies match softmax.
    # Live tokens with log-probs log(0.5), log(0.3), log(0.2).
    logits3 = torch.full((1, 64000), float('-inf'))
    logits3[0, 10] = math.log(0.5)
    logits3[0, 20] = math.log(0.3)
    logits3[0, 30] = math.log(0.2)
    g = torch.Generator(device='cpu').manual_seed(2)
    draws = [int(sample_next_t1(logits3, g).item()) for _ in range(2000)]
    for tid, exp in ((10, 0.5), (20, 0.3), (30, 0.2)):
        freq = draws.count(tid) / len(draws)
        assert abs(freq - exp) < 0.05, f'T=1.0 freq {tid}: {freq:.3f} != {exp}'
    assert set(draws) == {10, 20, 30}, f'unexpected tokens sampled {set(draws)}'
    # 6d. Deterministic given the seed.
    g1 = torch.Generator(device='cpu').manual_seed(3)
    g2 = torch.Generator(device='cpu').manual_seed(3)
    d1 = [int(sample_next_t1(logits3, g1).item()) for _ in range(50)]
    d2 = [int(sample_next_t1(logits3, g2).item()) for _ in range(50)]
    assert d1 == d2, 'sampler not deterministic given the seed'
    # 6e. Greedy (t5.greedy_next, the production path diag-3 uses
    # via generate_cached_greedy): argmax, masked ids never win.
    import train_rloo_v50 as t5g
    logits4 = torch.zeros(1, 64000)
    logits4[0, 0] = 100.0
    logits4[0, 2] = 100.0
    logits4[0, 4] = 100.0
    logits4[0, 777] = 50.0
    assert int(t5g.greedy_next(logits4).item()) == 777, 'greedy picked a masked id'
    print('SAMPLER_OK sample_next_t1: masked ids never sampled; top_p spike keeps only top-1; T=1.0 frequencies match softmax (0.50/0.30/0.20 within 0.05); deterministic; greedy argmax skips masked ids')
    # 7. Batching: the REAL build_sample_rows on CPU (real tokenizer).
    prompts = [{'gen_prompt': f"Question:{w.format(a=a)}\n"}
               for a, w in [(7, PA1A_WORDINGS[0]), (3, PA1A_WORDINGS[1]),
                            (8, PA1A_WORDINGS[2]), (0, PA1A_WORDINGS[0])]]
    batches = build_sample_rows(prompts, 16, tok, batch_rows=32)
    batches2 = build_sample_rows(prompts, 16, tok, batch_rows=32)
    assert batches == batches2, 'batching not deterministic'
    total_rows = sum(len(b) for b in batches)
    assert total_rows == 4 * 16, f'batch rows {total_rows} != 64'
    assert all(len(b) <= 32 for b in batches), 'batch exceeds BATCH_ROWS'
    seen = set()
    for b in batches:
        lens = {len(ids) for (_pi, _si, ids) in b}
        assert len(lens) == 1, f'mixed lengths in one batch {lens}'
        for (pi, si, _ids) in b:
            assert (pi, si) not in seen, f'duplicate row {(pi, si)}'
            seen.add((pi, si))
    assert len(seen) == 64, f'rows covered {len(seen)} != 64'
    print(f'BATCHING_OK {len(batches)} batches, 64 rows, same-length groups, chunked <= 32, deterministic')
    # 8. Aggregation + decision (the REAL functions).
    st = pass_at_k_stats([16, 0, 8, 1, 0], k=16)
    assert st['n'] == 5 and st['n_pass'] == 3 and st['pass_at_k'] == 0.6
    assert abs(st['mean_correct_rate'] - (1 + 0 + 0.5 + 0.0625 + 0) / 5) < 1e-12
    assert pass_at_k_stats([0, 0, 0], k=16)['pass_at_k'] == 0.0
    assert pass_at_k_stats([16, 16], k=16)['pass_at_k'] == 1.0
    assert decide_diag(0.0, 0.0)[0] == 'NO-SIGNAL'
    assert decide_diag(0.02, 0.0)[0] == 'SIGNAL'
    assert decide_diag(0.0, 0.06)[0] == 'SIGNAL'
    assert decide_diag(0.5, 0.5)[0] == 'SIGNAL'
    print('AGGREGATION_OK pass_at_k_stats on known lists; DECIDE_OK SIGNAL iff either Pass@16 > 0, else NO-SIGNAL')
    print('PROBE_DIAG_PASS64_V1_SELFTEST_OK')


# ---------------------------------------------------------------- main
def main():
    # FIRST OUTPUT — before any heavy import and before any network
    # call (this probe makes none).
    print('DIAG_PROBE_START pass64 v1 — read-only, no network, no Drive', flush=True)
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['self_test', 'all'], default='all')
    ap.add_argument('--selftest', action='store_true',
                    help='alias for --mode self_test')
    ap.add_argument('--workdir', default=HERE)
    ap.add_argument('--base', default=None,
                    help='model checkpoint path (default workdir/midtrain-13456.pt)')
    ap.add_argument('--tok', default=None, help='tokenizer path')
    ap.add_argument('--cfg', default=None, help='config path')
    ap.add_argument('--out', default=None,
                    help='output JSON path (default workdir/diag_pass64_results.json)')
    ap.add_argument('--batch-rows', type=int, default=BATCH_ROWS)
    args = ap.parse_args()
    if args.selftest:
        args.mode = 'self_test'
    if args.mode == 'self_test':
        self_test()
        return 0
    import torch
    import train_rloo_v50 as t5
    from tokenizers import Tokenizer
    assert torch.cuda.is_available(), 'DIAG_NEEDS_CUDA'
    base, tok_path, cfg_path = resolve_paths(args.workdir, args.base,
                                             args.tok, args.cfg)
    for p, name in ((base, 'base'), (tok_path, 'tokenizer'),
                    (cfg_path, 'config')):
        assert os.path.exists(p), f'DIAG_FILE_MISSING {name} {p}'
    assert os.path.getsize(base) == BASE_SIZE, \
        f'DIAG_BASE_SIZE {os.path.getsize(base)} != {BASE_SIZE}'
    print(f'DIAG_BASE_OK {base} {BASE_SIZE} B (md5 {BASE_MD5} verified offline 2026-12-10)', flush=True)
    tok = Tokenizer.from_file(tok_path)
    assert tok.get_vocab_size() == 16000, 'TOK_VOCAB_NOT_16000'
    # load_model resolves the tokenizer from its workdir argument,
    # so pass the tokenizer's directory as the workdir.
    tok_dir = os.path.dirname(tok_path)
    model, _cfg, _tok, _step = t5.load_model(tok_dir, base, cfg_path)
    assert _step == BASE_STEP, f'DIAG_BASE_STEP {_step} != {BASE_STEP}'
    gen = torch.Generator(device='cpu').manual_seed(SEED_SAMPLE)
    out_path = args.out or os.path.join(args.workdir, 'diag_pass64_results.json')
    out = {'probe': 'diag_pass64_v1', 'base_step': BASE_STEP,
           'base_path': base, 'base_size_bytes': BASE_SIZE,
           'base_md5': BASE_MD5,
           'seeds': {'diag1': SEED_DIAG1, 'diag2': SEED_DIAG2,
                     'diag3': SEED_DIAG3, 'sample': SEED_SAMPLE},
           'sampling': {'temperature': TEMP, 'top_p': TOP_P,
                        'n_samples': N_SAMPLES, 'batch_rows': args.batch_rows,
                        'max_new': MAX_NEW}}
    # 1. Successor Pass@16.
    d1 = run_sampled(model, tok, build_diag1_items(),
                     lambda it: it['a'] + 1, gen, args.batch_rows)
    s1 = pass_at_k_stats([r['n_correct'] for r in d1])
    out['diag1_successor_pass16'] = {
        'summary': s1,
        'per_item': [{'a': r['item']['a'], 'q': r['item']['q'],
                      'target': r['target'], 'n_correct': r['n_correct'],
                      'pass': r['pass'], 'correct_rate': r['correct_rate'],
                      'firsts': r['firsts'], 'gens': r['gens']} for r in d1]}
    print(f"DIAG1_PASS16 {s1['n_pass']}/{s1['n']} pass_at_16 {s1['pass_at_k']:.2f} "
          f"mean_correct_rate {s1['mean_correct_rate']:.3f}", flush=True)
    # 2. Fresh-sum Pass@16.
    d2 = run_sampled(model, tok, build_diag2_items(),
                     lambda it: v6.result_of(it['op'], it['a'], it['b']),
                     gen, args.batch_rows)
    s2 = pass_at_k_stats([r['n_correct'] for r in d2])
    out['diag2_fresh_sums_pass16'] = {
        'summary': s2,
        'per_item': [{'op': r['item']['op'], 'a': r['item']['a'],
                      'b': r['item']['b'], 'q': r['item']['q'],
                      'target': r['target'], 'n_correct': r['n_correct'],
                      'pass': r['pass'], 'correct_rate': r['correct_rate'],
                      'firsts': r['firsts'], 'gens': r['gens']} for r in d2]}
    print(f"DIAG2_PASS16 {s2['n_pass']}/{s2['n']} pass_at_16 {s2['pass_at_k']:.2f} "
          f"mean_correct_rate {s2['mean_correct_rate']:.3f}", flush=True)
    # 3. Prompt-seeded initiation, greedy.
    d3 = run_diag3_greedy(model, tok, build_diag3_items())
    n3 = sum(1 for r in d3 if r['correct'])
    frac3 = n3 / len(d3)
    out['diag3_prompt_seeded'] = {
        'n': len(d3), 'n_correct': n3, 'fraction_correct': frac3,
        'per_item': d3}
    print(f"DIAG3_SEEDED {n3}/{len(d3)} fraction_correct {frac3:.2f}", flush=True)
    d, reason = decide_diag(s1['pass_at_k'], s2['pass_at_k'])
    out['decision'] = d
    out['decision_reason'] = reason
    out['diag3_fraction_correct'] = frac3
    json.dump(out, open(out_path, 'w'), indent=1)
    print(f'DIAG_DECISION {d} ({reason}); prompt-seeded fraction {frac3:.2f}', flush=True)
    print(f'DIAG_RESULTS_WRITTEN {out_path}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
