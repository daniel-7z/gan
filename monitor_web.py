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

HTML = r"""<!DOCTYPE html>
<html lang="zh-TW">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>🐦 黑冠麻鷺 GAN 訓練監控</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { background: #0d1117; color: #c9d1d9; font-family: 'SF Mono', 'Fira Code', monospace; padding: 20px; }
  h1 { color: #58a6ff; font-size: 24px; margin-bottom: 20px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-bottom: 24px; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 20px; }
  .card h2 { color: #8b949e; font-size: 12px; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 8px; }
  .card .value { font-size: 28px; font-weight: bold; color: #58a6ff; }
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
  .section-title { color: #8b949e; font-size: 12px; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 12px; }
  .gauge-container { display: flex; align-items: center; gap: 12px; margin-bottom: 10px; }
  .gauge-label { color: #8b949e; font-size: 12px; width: 80px; flex-shrink: 0; }
  .gauge-bar { flex: 1; background: #21262d; border-radius: 4px; height: 16px; overflow: hidden; position: relative; }
  .gauge-fill { height: 100%; border-radius: 4px; transition: width 0.5s ease; }
  .gauge-fill.cpu { background: linear-gradient(90deg, #2ea043, #f0883e); }
  .gauge-fill.gpu { background: linear-gradient(90deg, #58a6ff, #bc8cff); }
  .gauge-fill.ram { background: linear-gradient(90deg, #39d353, #f85149); }
  .gauge-fill.vram { background: linear-gradient(90deg, #79c0ff, #f778ba); }
  .gauge-value { color: #c9d1d9; font-size: 12px; width: 100px; text-align: right; flex-shrink: 0; }
  .gauge-fill.warn { }
  .gauge-fill.crit { animation: pulse 1s infinite; }
  .hw-detail { color: #484f58; font-size: 11px; margin-top: 2px; padding-left: 92px; }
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

<!-- 硬體監控 -->
<div class="card" style="margin-bottom: 16px;">
  <h2>系統資源</h2>
  <div style="margin-top: 12px;">
    <div class="gauge-container">
      <div class="gauge-label">🖥️ CPU</div>
      <div class="gauge-bar"><div class="gauge-fill cpu" id="cpu-bar" style="width:0%"></div></div>
      <div class="gauge-value" id="cpu-val">-</div>
    </div>
    <div class="gauge-container">
      <div class="gauge-label">🎮 GPU</div>
      <div class="gauge-bar"><div class="gauge-fill gpu" id="gpu-bar" style="width:0%"></div></div>
      <div class="gauge-value" id="gpu-val">-</div>
    </div>
    <div class="gauge-container">
      <div class="gauge-label">💾 RAM</div>
      <div class="gauge-bar"><div class="gauge-fill ram" id="ram-bar" style="width:0%"></div></div>
      <div class="gauge-value" id="ram-val">-</div>
    </div>
    <div class="gauge-container">
      <div class="gauge-label">🎮 VRAM</div>
      <div class="gauge-bar"><div class="gauge-fill vram" id="vram-bar" style="width:0%"></div></div>
      <div class="gauge-value" id="vram-val">-</div>
    </div>
    <div class="hw-detail" id="hw-detail"></div>
  </div>
</div>

<!-- 硬體趨勢圖 -->
<div class="chart">
  <div class="section-title">系統資源趨勢</div>
  <canvas id="hwChart"></canvas>
</div>

<div class="chart">
  <div class="section-title">損失趨勢</div>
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
let hwHistory = { cpu: [], gpu: [], ram: [], vram: [], ts: [] };
const HW_MAX = 120;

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

  ctx.strokeStyle = '#21262d'; ctx.lineWidth = 1;
  for (let i = 0; i < 5; i++) {
    const yy = pad.top + (i / 4) * h;
    ctx.beginPath(); ctx.moveTo(pad.left, yy); ctx.lineTo(pad.left + w, yy); ctx.stroke();
    ctx.fillStyle = '#484f58'; ctx.font = '10px monospace';
    ctx.fillText((maxV - (i / 4) * (maxV - minV)).toFixed(2), 2, yy + 4);
  }
  ctx.strokeStyle = '#f85149'; ctx.lineWidth = 1.5; ctx.beginPath();
  lossHistory.d.forEach((v, i) => { i === 0 ? ctx.moveTo(x(i), y(v)) : ctx.lineTo(x(i), y(v)); }); ctx.stroke();
  ctx.strokeStyle = '#58a6ff'; ctx.lineWidth = 1.5; ctx.beginPath();
  lossHistory.g.forEach((v, i) => { i === 0 ? ctx.moveTo(x(i), y(v)) : ctx.lineTo(x(i), y(v)); }); ctx.stroke();

  ctx.fillStyle = '#f85149'; ctx.fillRect(pad.left + 10, pad.top + 5, 12, 3);
  ctx.fillStyle = '#8b949e'; ctx.font = '11px monospace'; ctx.fillText('D loss', pad.left + 26, pad.top + 10);
  ctx.fillStyle = '#58a6ff'; ctx.fillRect(pad.left + 90, pad.top + 5, 12, 3);
  ctx.fillStyle = '#8b949e'; ctx.fillText('G loss', pad.left + 106, pad.top + 10);
  ctx.fillStyle = '#484f58'; ctx.font = '10px monospace';
  ctx.fillText('Epoch ' + lossHistory.epochs[0], pad.left, canvas.height - 5);
  ctx.fillText('Epoch ' + lossHistory.epochs[lossHistory.epochs.length - 1], pad.left + w - 60, canvas.height - 5);
}

function drawHwChart() {
  const canvas = document.getElementById('hwChart');
  const ctx = canvas.getContext('2d');
  const rect = canvas.parentElement.getBoundingClientRect();
  canvas.width = rect.width - 32;
  canvas.height = 200;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (hwHistory.ts.length < 2) return;

  const pad = { top: 10, right: 10, bottom: 30, left: 40 };
  const w = canvas.width - pad.left - pad.right;
  const h = canvas.height - pad.top - pad.bottom;
  const n = hwHistory.ts.length;
  function x(i) { return pad.left + (i / (n - 1)) * w; }
  function y(v) { return pad.top + (1 - v / 100) * h; }

  // Grid 0-100%
  ctx.strokeStyle = '#21262d'; ctx.lineWidth = 1;
  for (let p = 0; p <= 100; p += 25) {
    const yy = y(p);
    ctx.beginPath(); ctx.moveTo(pad.left, yy); ctx.lineTo(pad.left + w, yy); ctx.stroke();
    ctx.fillStyle = '#484f58'; ctx.font = '10px monospace';
    ctx.fillText(p + '%', 2, yy + 4);
  }

  const series = [
    { data: hwHistory.cpu, color: '#2ea043', label: 'CPU' },
    { data: hwHistory.gpu, color: '#bc8cff', label: 'GPU' },
    { data: hwHistory.ram, color: '#39d353', label: 'RAM' },
    { data: hwHistory.vram, color: '#f778ba', label: 'VRAM' },
  ];

  series.forEach((s, si) => {
    ctx.strokeStyle = s.color; ctx.lineWidth = 1.5; ctx.beginPath();
    s.data.forEach((v, i) => { i === 0 ? ctx.moveTo(x(i), y(v)) : ctx.lineTo(x(i), y(v)); });
    ctx.stroke();
    // Legend
    const lx = pad.left + 10 + si * 80;
    ctx.fillStyle = s.color; ctx.fillRect(lx, pad.top + 5, 12, 3);
    ctx.fillStyle = '#8b949e'; ctx.font = '11px monospace'; ctx.fillText(s.label, lx + 16, pad.top + 10);
  });

  // Time labels
  ctx.fillStyle = '#484f58'; ctx.font = '10px monospace';
  if (hwHistory.ts.length > 0) {
    const fmt = t => new Date(t).toLocaleTimeString();
    ctx.fillText(fmt(hwHistory.ts[0]), pad.left, canvas.height - 5);
    ctx.fillText(fmt(hwHistory.ts[n - 1]), pad.left + w - 60, canvas.height - 5);
  }
}

function updateGauge(id, pct, detail) {
  const bar = document.getElementById(id + '-bar');
  const val = document.getElementById(id + '-val');
  bar.style.width = Math.min(pct, 100) + '%';
  val.textContent = detail;
  bar.classList.remove('warn', 'crit');
  if (pct > 90) bar.classList.add('crit');
  else if (pct > 75) bar.classList.add('warn');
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

    document.getElementById('epoch').textContent = data.epoch ? data.epoch.toLocaleString() : '-';
    document.getElementById('eta').textContent = data.eta || '-';

    if (data.loss_d !== null) {
      document.getElementById('loss').textContent = 'D: ' + data.loss_d;
      document.getElementById('loss-detail').textContent = 'G: ' + data.loss_g + ' | LR: ' + data.lr;
    }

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
        if (lossHistory.epochs.length > 200) { lossHistory.epochs.shift(); lossHistory.d.shift(); lossHistory.g.shift(); }
        drawChart();
      }
    }

    // Hardware
    const hw = data.hardware;
    if (hw) {
      updateGauge('cpu', hw.cpu_pct, hw.cpu_pct.toFixed(0) + '%');
      updateGauge('gpu', hw.gpu_pct, hw.gpu_pct.toFixed(0) + '% | ' + hw.gpu_temp + '°C');
      updateGauge('ram', hw.ram_pct, hw.ram_used + ' / ' + hw.ram_total);
      updateGauge('vram', hw.vram_pct, hw.vram_used + ' / ' + hw.vram_total);
      document.getElementById('hw-detail').textContent =
        'GPU: ' + hw.gpu_name + ' | GPU Power: ' + hw.gpu_power;

      hwHistory.cpu.push(hw.cpu_pct);
      hwHistory.gpu.push(hw.gpu_pct);
      hwHistory.ram.push(hw.ram_pct);
      hwHistory.vram.push(hw.vram_pct);
      hwHistory.ts.push(Date.now());
      if (hwHistory.ts.length > HW_MAX) {
        hwHistory.cpu.shift(); hwHistory.gpu.shift();
        hwHistory.ram.shift(); hwHistory.vram.shift();
        hwHistory.ts.shift();
      }
      drawHwChart();
    }

    // Log
    const logEl = document.getElementById('log');
    logEl.innerHTML = data.log.map(line => {
      const cls = line.includes('✅') ? 'save' : '';
      return '<div class="log-line ' + cls + '">' + line + '</div>';
    }).join('');
    logEl.scrollTop = logEl.scrollHeight;

    // Images
    const imgEl = document.getElementById('images');
    if (data.images.length > 0) {
      imgEl.innerHTML = data.images.map(img =>
        '<div><img src="/images/' + img + '" alt="' + img + '"><div class="label">' + img + '</div></div>'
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
window.addEventListener('resize', () => { drawChart(); drawHwChart(); });
</script>
</body>
</html>"""


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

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


def get_hardware():
    """取得 CPU / GPU / RAM 使用率"""
    hw = {
        'cpu_pct': 0,
        'gpu_pct': 0,
        'gpu_temp': 0,
        'gpu_power': '-',
        'gpu_name': '-',
        'ram_pct': 0,
        'ram_used': '-',
        'ram_total': '-',
        'vram_pct': 0,
        'vram_used': '-',
        'vram_total': '-',
    }

    # CPU
    try:
        with open('/proc/stat') as f:
            line = f.readline()
        parts = line.split()
        idle = int(parts[4])
        total = sum(int(x) for x in parts[1:])

        if not hasattr(get_hardware, '_prev_cpu'):
            get_hardware._prev_cpu = (idle, total)

        prev_idle, prev_total = get_hardware._prev_cpu
        d_idle = idle - prev_idle
        d_total = total - prev_total
        if d_total > 0:
            hw['cpu_pct'] = round((1 - d_idle / d_total) * 100, 1)
        get_hardware._prev_cpu = (idle, total)
    except Exception:
        pass

    # RAM
    try:
        with open('/proc/meminfo') as f:
            mem = {}
            for line in f:
                parts = line.split()
                key = parts[0].rstrip(':')
                mem[key] = int(parts[1])

        total_kb = mem.get('MemTotal', 0)
        avail_kb = mem.get('MemAvailable', 0)
        used_kb = total_kb - avail_kb
        hw['ram_pct'] = round(used_kb / total_kb * 100, 1) if total_kb > 0 else 0
        hw['ram_used'] = f'{used_kb / 1048576:.1f}G'
        hw['ram_total'] = f'{total_kb / 1048576:.1f}G'
    except Exception:
        pass

    # GPU (nvidia-smi)
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=utilization.gpu,temperature.gpu,power.draw,memory.used,memory.total,name',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            parts = [p.strip() for p in result.stdout.strip().split(',')]
            hw['gpu_pct'] = float(parts[0])
            hw['gpu_temp'] = int(parts[1])
            hw['gpu_power'] = parts[2] + 'W'
            vram_used = float(parts[3])
            vram_total = float(parts[4])
            hw['vram_pct'] = round(vram_used / vram_total * 100, 1) if vram_total > 0 else 0
            hw['vram_used'] = f'{vram_used / 1024:.1f}G'
            hw['vram_total'] = f'{vram_total / 1024:.1f}G'
            hw['gpu_name'] = parts[5]
    except Exception:
        pass

    return hw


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
        'hardware': None,
    }

    # 檢查 train.py 是否在跑
    try:
        result = subprocess.run(['pgrep', '-f', 'train.py'],
                                capture_output=True, text=True, timeout=5)
        status['running'] = result.returncode == 0
    except Exception:
        pass

    # 硬體資訊
    try:
        status['hardware'] = get_hardware()
    except Exception:
        pass

    # 讀 log
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, 'r') as f:
                lines = f.readlines()

            clean = [l.strip() for l in lines if l.strip() and 'UserWarning' not in l and 'schedulerG' not in l and 'schedulerD' not in l]
            status['log'] = clean[-20:]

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
