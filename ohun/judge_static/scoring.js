// Port of ohun/scoring.py for the page, so a judge's own voice note is scored
// with the same rule the validators use. tests/test_scoring_js.py checks that
// this file and the Python agree on every stored transcript.
const OTHER_WEIGHT = 0.7, ENGLISH_WEIGHT = 0.3, MAX_TRANSCRIPT_CHARS = 4000;
const YORUBA_LETTERS = new Set(['ẹ', 'ọ', 'ṣ']);
const TONE_MARKS = new Set(['\u0301', '\u0300', '\u0304']);
const YORUBA_BARE_WORDS = new Set(('ni mo o a won wa ti si fun ko ki se ri lo bi je pe nko abi sha sa ' +
  'oga ejo jowo ese owo ile oja omo iya baba egbon aburo alhaji mama').split(' '));

function normalise(text) {
  text = text.toLowerCase().normalize('NFC');
  text = text.replace(/[^\p{L}\p{N}_\s'\u0300-\u036f]/gu, ' ');
  return text.split(/\s+/).filter(Boolean).join(' ');
}

function tagToken(token) {
  const decomposed = token.normalize('NFD');
  for (const ch of token) if (YORUBA_LETTERS.has(ch)) return 'yo';
  for (const ch of decomposed) if (TONE_MARKS.has(ch)) return 'yo';
  return YORUBA_BARE_WORDS.has(token) ? 'yo' : 'en';
}

// Word-level Levenshtein alignment; returns which reference tokens are matched.
// Like the Python side (jiwer on rapidfuzz), a shared prefix and suffix count as
// matches first, and ties in the middle break deletion, substitution,
// insertion, match, walking back from the end.
function alignHits(ref, hyp) {
  let p = 0;
  while (p < ref.length && p < hyp.length && ref[p] === hyp[p]) p++;
  let s = 0;
  while (s < ref.length - p && s < hyp.length - p && ref[ref.length - 1 - s] === hyp[hyp.length - 1 - s]) s++;
  const r = ref.slice(p, ref.length - s), h = hyp.slice(p, hyp.length - s);
  const n = r.length, m = h.length;
  const d = Array.from({ length: n + 1 }, (_, i) => { const row = new Int32Array(m + 1); row[0] = i; return row; });
  for (let j = 0; j <= m; j++) d[0][j] = j;
  for (let i = 1; i <= n; i++) for (let j = 1; j <= m; j++) {
    const c = r[i - 1] === h[j - 1] ? 0 : 1;
    d[i][j] = Math.min(d[i - 1][j - 1] + c, d[i - 1][j] + 1, d[i][j - 1] + 1);
  }
  const mid = new Array(n).fill(false);
  let i = n, j = m;
  while (i > 0 || j > 0) {
    if (i > 0 && d[i][j] === d[i - 1][j] + 1) i--;
    else if (i > 0 && j > 0 && r[i - 1] !== h[j - 1] && d[i][j] === d[i - 1][j - 1] + 1) { i--; j--; }
    else if (j > 0 && d[i][j] === d[i][j - 1] + 1) j--;
    else { mid[i - 1] = true; i--; j--; }
  }
  return { hits: [...new Array(p).fill(true), ...mid, ...new Array(s).fill(true)],
           wer: ref.length ? d[n][m] / ref.length : 1 };
}

function score(reference, hypothesis) {
  const ref = normalise(reference);
  if (!ref) throw new Error('empty reference');
  const tokens = ref.split(' ');
  const langs = tokens.map(tagToken);
  let hits = new Array(tokens.length).fill(false), wer = 1;
  if (hypothesis.length <= MAX_TRANSCRIPT_CHARS) {
    const hyp = normalise(hypothesis);
    if (hyp) ({ hits, wer } = alignHits(tokens, hyp.split(' ')));
  }
  const error = (lang) => {
    const idx = langs.map((l, i) => l === lang ? i : -1).filter(i => i >= 0);
    return idx.length ? [1 - idx.filter(i => hits[i]).length / idx.length, idx.length] : [0, 0];
  };
  const [otherErr, otherN] = error('yo'), [enErr, enN] = error('en');
  const penalty = otherN && enN ? OTHER_WEIGHT * otherErr + ENGLISH_WEIGHT * enErr : otherN ? otherErr : enErr;
  return { reward: Math.max(0, 1 - penalty), other_error: otherErr, english_error: enErr,
           wer: Math.min(wer, 1), hits, tokens, langs };
}

const OhunScore = { normalise, tagToken, score };
if (typeof module !== 'undefined' && module.exports) module.exports = OhunScore;
else globalThis.OhunScore = OhunScore;
