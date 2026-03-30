"""
GAN 訓練進度即時監控面板
啟動後開瀏覽器 http://localhost:8787
"""

import http.server
import json
import os
import re
import time
import subprocess

PORT = 8787
LOG_FILE = '/home/how/.openclaw/workspace/train.log'
RESULTS_DIR = '/home/how/.openclaw/workspace/results/images'

HTML = """<!DOCTYPE html>
<html lang="zh-TW">
<head>
<meta charset="UTF-8">
<title>🐦 黑冠麻鷺 GAN 訓練監控</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { background: #0d1117; color: #c9d1d9; font-family: 'SF Mono', 'Fira Code', monospace; padding: 20px; }
  h1 { color: #58a6ff; font-size: 24px; margin-bottom: 20px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; margin-bottom: 24px; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 20px; }
  .card h2 { color: #8b949e; font-size: 12px; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 8px; }
  .card .value { font-size: 32px; font-weight: bold; color: #58a6ff; }
  .card .sub { color: #8b949e; font-size: 13px; margin-top: 4px; }
  .progress-bar { background: #21262d; border-radius: 4px; height: 24px; margin: 16px 0; overflow: hidden; }
  .progress-fill { background: linear-gradient(90deg, #238636, #2ea043); height: 100%; border-radius: 4px; transition: width 0.5s ease; display: flex; align-items: center; justify-content: center; font-size: 12px; color: white; font-weight: bold; min-width: 40px; }
  .log-box { background: #0d1117; border: 1px solid #30363d; border-radius: 8px; padding: 16px; max-height: 300px; overflow-y: auto; font-size: 13px; line-height: 1.6; }
  .log-line { color: #c9d1d9; }
  .log-line.save { color: #2ea043; }
  .status { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 8px; }
  .status.running { background: #2ea043; animation: pulse 1.5s infinite; }
  .status.done { background: #58a6ff; }
  .status.stopped { background: #f85149; }
  @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.4; } }
  .update-time { color: #484f58; font-size: 12px; text-align: right; margin-top: 8px; }
  .images { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-top: 16px; }
  .images img { width: 100%; border-radius: 6px; border: 1px solid #30363d; }
  .images .label { color: #8b949e; font-size: 12px; text-align: center; margin-top: 4px; }
  .chart { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 16px; margin-bottom: 16px; }
  canvas { width: 100% !important; height: 200px !important; }
</style>
</head>
<body>

<h1>🐦 黑冠麻鷺 GAN 訓練監控</h1>

<div class="grid">
  <div class="card">
    <h2>狀態</h2>
    <div class="value" id="status"><span class="status running"></span>載入中...</div>
  </div>
  <div class="card">
    <h2>目前 Epoch</h2>
    <div class="value" id="epoch">-</div>
    <div class="sub" id="epoch-total">/ 50,000</div>
  </div>
  <div class="card">
    <h2>預估剩餘時間</h2>
    <div class="value" id="eta">-</div>
  </div>
  <div class="card">
    <h2>損失值</h2>
    <div class="value" id="loss">-</div>
    <div class="sub" id="loss-detail"></div>
  </div>
</div>

<div class="progress-bar">
  <div class="progress-fill" id="progress" style="width: 0%">0%</div>
</div>

<div class="chart">
  <h2 style="color: #8b949e; font-size: 12px; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 12px;">損失趨勢</h2>
  <canvas id="lossChart"></canvas>
</div>

<div class="card" style="margin-bottom: 16px;">
  <h2>已儲存的生成結果</h2>
  <div class="images" id="images"></div>
</div>

<div class="card">
  <h2>訓練日誌（最近 20 行）</h2>
  <div class="log-box" id="log"></div>
</div>

<div class="update-time" id="update-time"></div>

<script>
let lossHistory = { d: [], g: [], epochs: [] };

function drawChart() {
  const canvas = document.getElementById('lossChart');
  const ctx = canvas.getContext('2d');
  const rect = canvas.parentElement.getBoundingClientRect();
  canvas.width = rect.width - 32;
  canvas.height = 200;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (lossHistory.epochs.length < 2) return;

  const pad = { top: 10, right: 10, bottom: 30, left: 50 };
  const w = canvas.width - pad.left - pad.right;
  const h = canvas.height - pad.top - pad.bottom;

  const allVals = [...lossHistory.d, ...lossHistory.g];
  const minV = Math.min(...allVals) * 0.9;
  const maxV = Math.max(...allVals) * 1.1;

  function x(i) { return pad.left + (i / (lossHistory.epochs.length - 1)) * w; }
  function y(v) { return pad.top + (1 - (v - minV) / (maxV - minV)) * h; }

  // Grid
  ctx.strokeStyle = '#21262d';
  ctx.lineWidth = 1;
  for (let i = 0; i < 5; i++) {
    const yy = pad.top + (i / 4) * h;
    ctx.beginPath(); ctx.moveTo(pad.left, yy); ctx.lineTo(pad.left + w, yy); ctx.stroke();
    ctx.fillStyle = '#484f58'; ctx.font = '10px monospace';
    ctx.fillText((maxV - (i / 4) * (maxV - minV)).toFixed(2), 2, yy + 4);
  }

  // D loss
  ctx.strokeStyle = '#f85149';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  lossHistory.d.forEach((v, i) => { i === 0 ? ctx.moveTo(x(i), y(v)) : ctx.lineTo(x(i), y(v)); });
  ctx.stroke();

  // G loss
  ctx.strokeStyle = '#58a6ff';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  lossHistory.g.forEach((v, i) => { i === 0 ? ctx.moveTo(x(i), y(v)) : ctx.lineTo(x(i), y(v)); });
  ctx.stroke();

  // Legend
  ctx.fillStyle = '#f85149'; ctx.fillRect(pad.left + 10, pad.top + 5, 12, 3);
  ctx.fillStyle = '#8b949e'; ctx.font = '11px monospace'; ctx.fillText('D loss', pad.left + 26, pad.top + 10);
  ctx.fillStyle = '#58a6ff'; ctx.fillRect(pad.left + 90, pad.top + 5, 12, 3);
  ctx.fillStyle = '#8b949e'; ctx.fillText('G loss', pad.left + 106, pad.top + 10);

  // X axis label
  ctx.fillStyle = '#484f58'; ctx.font = '10px monospace';
  ctx.fillText('Epoch ' + lossHistory.epochs[0], pad.left, canvas.height - 5);
  const lastEp = lossHistory.epochs[lossHistory.epochs.length - 1];
  ctx.fillText('Epoch ' + lastEp, pad.left + w - 60, canvas.height - 5);
}

async function update() {
  try {
    const res = await fetch('/api/status');
    const data = await res.json();

    // Status
    const statusEl = document.getElementById('status');
    if (data.running) {
      statusEl.innerHTML = '<span class="status running"></span>訓練中';
    } else if (data.completed) {
      statusEl.innerHTML = '<span class="status done"></span>已完成 🎉';
    } else {
      statusEl.innerHTML = '<span class="status stopped"></span>已停止';
    }

    // Epoch
    document.getElementById('epoch').textContent = data.epoch ? data.epoch.toLocaleString() : '-';

    // ETA
    document.getElementById('eta').textContent = data.eta || '-';

    // Loss
    if (data.loss_d !== null) {
      document.getElementById('loss').textContent = `D: ${data.loss_d}`;
      document.getElementById('loss-detail').textContent = `G: ${data.loss_g} | LR: ${data.lr}`;
    }

    // Progress
    const pct = data.epoch ? (data.epoch / 50000 * 100).toFixed(1) : 0;
    const progEl = document.getElementById('progress');
    progEl.style.width = pct + '%';
    progEl.textContent = pct + '%';

    // Loss chart
    if (data.epoch && data.loss_d) {
      const lastEp = lossHistory.epochs[lossHistory.epochs.length - 1];
      if (data.epoch !== lastEp) {
        lossHistory.epochs.push(data.epoch);
        lossHistory.d.push(parseFloat(data.loss_d));
        lossHistory.g.push(parseFloat(data.loss_g));
        if (lossHistory.epochs.length > 200) {
          lossHistory.epochs.shift(); lossHistory.d.shift(); lossHistory.g.shift();
        }
        drawChart();
      }
    }

    // Log
    const logEl = document.getElementById('log');
    logEl.innerHTML = data.log.map(line => {
      const cls = line.includes('✅') ? 'save' : '';
      return `<div class="log-line ${cls}">${line}</div>`;
    }).join('');
    logEl.scrollTop = logEl.scrollHeight;

    // Images
    const imgEl = document.getElementById('images');
    if (data.images.length > 0) {
      imgEl.innerHTML = data.images.map(img =>
        `<div><img src="/images/${img}" alt="${img}"><div class="label">${img}</div></div>`
      ).join('');
    } else {
      imgEl.innerHTML = '<div style="color:#484f58">尚無生成結果</div>';
    }

    document.getElementById('update-time').textContent = '最後更新: ' + new Date().toLocaleTimeString();
  } catch(e) {
    console.error(e);
  }
}

update();
setInterval(update, 10000);
window.addEventListener('resize', drawChart);
</script>
</body>
</html>"""


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # 靜音

    def do_GET(self):
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(HTML.encode())

        elif self.path == '/api/status':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps(get_status()).encode())

        elif self.path.startswith('/images/'):
            fname = self.path[8:]
            fpath = os.path.join(RESULTS_DIR, fname)
            if os.path.exists(fpath) and '..' not in fname:
                self.send_response(200)
                self.send_header('Content-Type', 'image/png')
                self.end_headers()
                with open(fpath, 'rb') as f:
                    self.wfile.write(f.read())
            else:
                self.send_response(404)
                self.end_headers()
        else:
            self.send_response(404)
            self.end_headers()


def get_status():
    status = {
        'running': False,
        'completed': False,
        'epoch': None,
        'eta': None,
        'loss_d': None,
        'loss_g': None,
        'lr': None,
        'log': [],
        'images': [],
    }

    # 檢查 train.py 是否在跑
    try:
        result = subprocess.run(['pgrep', '-f', 'train.py'],
                                capture_output=True, text=True, timeout=5)
        status['running'] = result.returncode == 0
    except Exception:
        pass

    # 讀 log
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, 'r') as f:
                lines = f.readlines()

            # 最近 20 行有意義的
            clean = [l.strip() for l in lines if l.strip() and 'UserWarning' not in l and 'schedulerG' not in l and 'schedulerD' not in l]
            status['log'] = clean[-20:]

            # 解析最新進度
            epoch_lines = [l for l in lines if re.match(r'\s*\[\s*\d+/\d+\]', l)]
            if epoch_lines:
                last = epoch_lines[-1].strip()
                m = re.search(r'\[\s*(\d+)/(\d+)\].*D:\s*([\d.]+).*G:\s*([\d.]+).*LR:\s*([\d.]+).*ETA:\s*(.+)', last)
                if m:
                    status['epoch'] = int(m.group(1))
                    status['loss_d'] = m.group(3)
                    status['loss_g'] = m.group(4)
                    status['lr'] = m.group(5)
                    status['eta'] = m.group(6).strip()

            # 檢查是否完成
            if any('訓練完成' in l for l in lines):
                status['completed'] = True

        except Exception:
            pass

    # 已生成的圖片
    if os.path.exists(RESULTS_DIR):
        imgs = sorted([f for f in os.listdir(RESULTS_DIR)
                       if f.endswith('.png') and not os.path.isdir(os.path.join(RESULTS_DIR, f))])
        status['images'] = imgs

    return status


if __name__ == '__main__':
    print(f'🐦 GAN 訓練監控面板')
    print(f'📡 http://localhost:{PORT}')
    server = http.server.HTTPServer(('0.0.0.0', PORT), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\n已關閉')
