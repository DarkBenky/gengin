# tiny training monitor: receives POSTs from train_genetic.py and shows a live page
# run on the VM: python track_games.py   then open http://<vm-ip>:8088
# trainer points at it with MONITOR_URL=http://<vm-ip>:8088

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 8088
MAX_GAMES = 40

state = {
    "generation": 0,
    "mutation": 0.0,
    "vsB": None,
    "vsBase": None,
    "promoted": False,
    "position": None,
    "games": [],
    "history": [],
    "log": [],
}
lock = threading.Lock()

PAGE = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>chess training</title>
<style>
  body { background:#111; color:#ddd; font:13px/1.4 monospace; margin:0; padding:16px; }
  h1 { font-size:13px; margin:0 0 10px; color:#777; font-weight:normal; text-transform:uppercase; letter-spacing:1px; }
  .row { display:flex; gap:20px; align-items:flex-start; flex-wrap:wrap; margin-bottom:16px; }
  .stats { display:flex; gap:10px; flex-wrap:wrap; margin-bottom:16px; }
  .stat { background:#1a1a1a; padding:8px 14px; border-radius:4px; min-width:90px; }
  .stat b { display:block; font-size:19px; color:#fff; }
  .stat span { color:#666; font-size:11px; }
  .on { color:#4f4 !important; }
  .off { color:#f66 !important; }
  .panel { background:#161616; padding:12px; border-radius:4px; }
  #board { display:grid; grid-template-columns:repeat(8,42px); grid-template-rows:repeat(8,42px); }
  .sq { display:flex; align-items:center; justify-content:center; }
  .light { background:#b9b9b9; }
  .dark { background:#5c5c5c; }
  .piece { font-size:30px; line-height:1; user-select:none; }
  .piece.w { color:#fff; text-shadow:0 0 2px #000,0 0 2px #000; }
  .piece.b { color:#000; text-shadow:0 0 2px #fff; }
  .meta { color:#777; font-size:11px; margin-top:8px; max-width:340px; }
  .game { border-left:3px solid #333; padding:4px 10px; margin-bottom:5px; background:#151515; font-size:12px; }
  .game.win { border-color:#4f4; }
  .game.loss { border-color:#f66; }
  .game.draw { border-color:#888; }
  table { border-collapse:collapse; width:100%; font-size:12px; }
  td { text-align:left; padding:3px 8px; border-bottom:1px solid #222; }
  #chart { background:#161616; border-radius:4px; display:block; }
  .legend { color:#666; font-size:11px; margin-top:6px; }
</style>
</head>
<body>
<div class="stats">
  <div class="stat"><b id="gen">-</b><span>generation</span></div>
  <div class="stat"><b id="vsb">-</b><span>vs champion</span></div>
  <div class="stat"><b id="vsbase">-</b><span>vs base</span></div>
  <div class="stat"><b id="mut">-</b><span>mutation</span></div>
  <div class="stat"><b id="prom">-</b><span>last</span></div>
  <div class="stat"><b id="games">-</b><span>games seen</span></div>
</div>
<div class="row">
  <div class="panel">
    <h1>live board</h1>
    <div id="board"></div>
    <div class="meta" id="boardMeta">waiting for a game...</div>
  </div>
  <div>
    <h1>progress</h1>
    <canvas id="chart" width="560" height="240"></canvas>
    <div class="legend">green = score vs champion &middot; blue = score vs base &middot; orange = mutation &middot; dashed 0.5 = parity</div>
  </div>
</div>
<div class="row">
  <div class="panel" style="flex:1;min-width:380px">
    <h1>games</h1>
    <div id="gameList"></div>
  </div>
  <div class="panel" style="flex:1;min-width:280px">
    <h1>log</h1>
    <table><tbody id="log"></tbody></table>
  </div>
</div>
<script>
const GLYPH = { K:'\\u265A', Q:'\\u265B', R:'\\u265C', B:'\\u265D', N:'\\u265E', P:'\\u265F',
                k:'\\u265A', q:'\\u265B', r:'\\u265C', b:'\\u265D', n:'\\u265E', p:'\\u265F' };

function esc(s){ return String(s == null ? '' : s).replace(/[<>&]/g, c => ({'<':'&lt;','>':'&gt;','&':'&amp;'}[c])); }

function sqHtml(r, f, piece){
  const light = (r + f) % 2 === 0;
  const isWhite = piece && piece === piece.toUpperCase();
  const cls = 'piece ' + (isWhite ? 'w' : 'b');
  return `<div class="sq ${light ? 'light' : 'dark'}"><span class="${cls}">${piece ? GLYPH[piece] : ''}</span></div>`;
}

function renderBoard(pos){
  const board = document.getElementById('board');
  if (!pos || !pos.fen){ board.innerHTML = ''; return; }
  const rows = pos.fen.split(' ')[0].split('/');
  let html = '';
  for (let r = 0; r < 8; r++){
    let file = 0;
    for (const ch of rows[r]){
      if (/\\d/.test(ch)){ for (let i = 0; i < +ch; i++) html += sqHtml(r, file++, ''); }
      else html += sqHtml(r, file++, ch);
    }
  }
  board.innerHTML = html;
  const ev = pos.eval == null ? '-' : Number(pos.eval).toFixed(3);
  document.getElementById('boardMeta').textContent =
    `gen ${pos.generation} | ${pos.white} vs ${pos.black} | ply ${pos.ply} | ${pos.turn === 'w' ? 'white' : 'black'} to move | eval ${ev}`;
}

function drawChart(history){
  const c = document.getElementById('chart'), ctx = c.getContext('2d');
  const W = c.width, H = c.height, P = 30;
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = '#262626'; ctx.lineWidth = 1;
  ctx.font = '10px monospace';
  for (let i = 0; i <= 4; i++){
    const y = P + (H - 2*P) * i / 4;
    ctx.beginPath(); ctx.moveTo(P, y); ctx.lineTo(W - P, y); ctx.stroke();
    ctx.fillStyle = '#555'; ctx.fillText((1 - i / 4).toFixed(2), 4, y + 3);
  }
  if (history.length < 2){
    ctx.fillStyle = '#444'; ctx.fillText('collecting data...', P, H / 2);
    return;
  }
  const n = history.length;
  const x = i => P + (W - 2*P) * i / (n - 1);
  const yVs = v => P + (H - 2*P) * (1 - v);
  const maxMut = history.reduce((m, h) => Math.max(m, h.mutation || 0), 1e-9);
  const yMut = v => P + (H - 2*P) * (1 - (v || 0) / maxMut);

  ctx.strokeStyle = '#333'; ctx.setLineDash([3, 3]);
  ctx.beginPath(); ctx.moveTo(P, yVs(0.5)); ctx.lineTo(W - P, yVs(0.5)); ctx.stroke();
  ctx.setLineDash([]);

  ctx.strokeStyle = '#e80'; ctx.lineWidth = 1.5;
  ctx.beginPath();
  history.forEach((h, i) => { const px = x(i), py = yMut(h.mutation); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
  ctx.stroke();

  ctx.strokeStyle = '#4f4'; ctx.lineWidth = 2;
  ctx.beginPath();
  history.forEach((h, i) => { const px = x(i), py = yVs(h.vsB); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
  ctx.stroke();

  ctx.strokeStyle = '#4af'; ctx.lineWidth = 2;
  ctx.beginPath();
  let started = false;
  history.forEach((h, i) => {
    if (h.vsBase == null){ started = false; return; }
    const px = x(i), py = yVs(h.vsBase);
    started ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
    started = true;
  });
  ctx.stroke();

  ctx.fillStyle = '#4f4';
  history.forEach((h, i) => {
    if (h.promoted) ctx.fillRect(x(i) - 2.5, yVs(h.vsB) - 2.5, 5, 5);
  });
}

async function tick(){
  try {
    const s = await (await fetch('/state')).json();
    document.getElementById('gen').textContent = s.generation;
    document.getElementById('vsb').textContent = s.vsB == null ? '-' : s.vsB.toFixed(2);
    document.getElementById('vsbase').textContent = s.vsBase == null ? '-' : s.vsBase.toFixed(2);
    document.getElementById('mut').textContent = s.mutation.toFixed(5);
    const p = document.getElementById('prom');
    p.textContent = s.promoted ? 'PROMOTED' : 'rejected';
    p.className = s.promoted ? 'on' : 'off';
    document.getElementById('games').textContent = s.games.length;
    renderBoard(s.position);
    drawChart(s.history);
    document.getElementById('gameList').innerHTML = s.games.slice().reverse().map(g =>
      `<div class="game ${g.result}">${esc(g.time)} gen ${g.generation} ${esc(g.white)} vs ${esc(g.black)} &middot; ${g.moves} moves &middot; ${esc(g.result)}</div>`
    ).join('');
    document.getElementById('log').innerHTML = s.log.slice().reverse().slice(0, 40).map(l =>
      `<tr><td>${esc(l.time)}</td><td>${esc(l.text)}</td></tr>`
    ).join('');
  } catch (e) {}
}
tick();
setInterval(tick, 800);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def sendJson(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == '/state':
            with lock:
                self.sendJson(state)
        elif self.path in ('/', '/index.html'):
            body = PAGE.encode()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        length = int(self.headers.get('Content-Length', 0))
        try:
            data = json.loads(self.rfile.read(length) or b'{}')
        except json.JSONDecodeError:
            self.send_response(400)
            self.end_headers()
            return
        with lock:
            if self.path == '/game':
                state['games'].append(data)
                del state['games'][:-MAX_GAMES]
            elif self.path == '/position':
                state['position'] = data
            elif self.path == '/generation':
                state.update({k: data[k] for k in ('generation', 'vsB', 'vsBase', 'mutation', 'promoted') if k in data})
                if 'vsB' in data:
                    state['history'].append({
                        'generation': data.get('generation', 0),
                        'vsB': data['vsB'],
                        'vsBase': data.get('vsBase'),
                        'mutation': data.get('mutation', 0.0),
                        'promoted': data.get('promoted', False),
                    })
                    del state['history'][:-500]
            if 'text' in data:
                state['log'].append({"time": data.get('time', ''), "text": data['text']})
                del state['log'][:-200]
        self.send_response(200)
        self.send_header('Content-Length', '0')
        self.end_headers()


def main():
    server = ThreadingHTTPServer(('0.0.0.0', PORT), Handler)
    print(f"monitor on http://0.0.0.0:{PORT}")
    server.serve_forever()


if __name__ == '__main__':
    main()
