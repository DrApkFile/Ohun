// Vercel function: stock Whisper large-v3 on Groq, for the page's try-it box.
// The key stays in Vercel's environment (GROQ_API_KEY); the browser never sees it.
// Groq's free plan caps this at 100 requests a day; a 429 from Groq is passed on.
const GROQ = 'https://api.groq.com/openai/v1/audio/transcriptions';
const MIN_BYTES = 1000;
const MAX_BYTES = 6 * 1024 * 1024;
const EXT = { 'audio/webm': 'webm', 'audio/ogg': 'ogg', 'audio/mp4': 'm4a', 'audio/mpeg': 'mp3', 'audio/wav': 'wav', 'audio/x-wav': 'wav', 'audio/flac': 'flac' };

const reply = (body, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json', 'cache-control': 'no-store' } });

export async function GET() {
  return reply({ model: 'whisper-large-v3', ready: Boolean(process.env.GROQ_API_KEY) });
}

export async function POST(request, { fetchImpl = fetch } = {}) {
  const key = process.env.GROQ_API_KEY;
  if (!key) return reply({ error: 'The stock model is not set up yet.' }, 503);
  const origin = request.headers.get('origin');
  const host = request.headers.get('host');
  if (origin && host && new URL(origin).host !== host) return reply({ error: 'Not allowed from another site.' }, 403);

  const type = (request.headers.get('content-type') || 'audio/webm').split(';')[0].trim();
  if (!type.startsWith('audio/')) return reply({ error: 'Send a voice note.' }, 415);
  const audio = await request.arrayBuffer();
  if (audio.byteLength < MIN_BYTES) return reply({ error: 'That recording is too short.' }, 422);
  if (audio.byteLength > MAX_BYTES) return reply({ error: 'That file is too large. Keep it under 30 seconds.' }, 413);

  const form = new FormData();
  form.append('file', new Blob([audio], { type }), `voice.${EXT[type] || 'webm'}`);
  form.append('model', 'whisper-large-v3');
  form.append('language', 'yo');  // same setting as the subnet's stock miner
  form.append('temperature', '0');
  form.append('response_format', 'json');

  const started = Date.now();
  let r;
  try {
    r = await fetchImpl(GROQ, { method: 'POST', headers: { authorization: `Bearer ${key}` }, body: form });
  } catch {
    return reply({ error: 'Could not reach the stock model.' }, 502);
  }
  if (r.status === 429) return reply({ error: 'The stock model has had its free share of requests for now. Try a sample voice note.' }, 429);
  if (!r.ok) return reply({ error: `The stock model answered ${r.status}.` }, 502);
  const j = await r.json().catch(() => ({}));
  return reply({ model: 'whisper-large-v3', text: String(j.text || '').trim(), seconds: (Date.now() - started) / 1000 });
}
