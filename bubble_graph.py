"""
bubble_graph.py
───────────────
Interactive physics-based 'Bubbles connected through Ties and Ropes' visualizer.
Embeds as an interactive HTML5 canvas component in Streamlit.
"""

from __future__ import annotations

import json
from typing import Any


def get_bubble_rope_html(nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> str:
    """Generates self-contained HTML/JS canvas for floating bubbles connected by elastic ropes."""
    payload = json.dumps({"nodes": nodes, "edges": edges})

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; user-select: none; }}
  body {{
    background: radial-gradient(circle at 50% 45%, #10244e 0%, #070c18 65%, #05070c 100%);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: #ffffff;
    height: 100vh;
    overflow: hidden;
    position: relative;
  }}
  .toolbar {{
    position: absolute;
    top: 14px;
    left: 16px;
    display: flex;
    gap: 6px;
    padding: 5px;
    background: rgba(8, 13, 24, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 10px;
    backdrop-filter: blur(10px);
    z-index: 20;
  }}
  .tool-btn {{
    background: transparent;
    border: 1px solid transparent;
    color: #cbd5e1;
    padding: 6px 12px;
    border-radius: 7px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.16s ease;
  }}
  .tool-btn:hover {{
    background: #101a30;
    border-color: rgba(148, 163, 184, 0.25);
    color: #ffffff;
  }}
  .legend {{
    position: absolute;
    bottom: 14px;
    left: 16px;
    display: flex;
    gap: 14px;
    background: rgba(8, 13, 24, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 10px;
    padding: 7px 14px;
    font-size: 11.5px;
    backdrop-filter: blur(10px);
    z-index: 20;
  }}
  .legend-item {{ display: flex; align-items: center; gap: 6px; color: #cbd5e1; }}
  .legend-dot {{ width: 8px; height: 8px; border-radius: 50%; }}
  .legend-dot.semantic {{ background: #ffffff; }}
  .legend-dot.episodic {{ background: #3b82f6; }}
  .legend-dot.procedural {{ background: #93c5fd; }}
  .legend-dot.temporary {{ background: #64748b; }}

  .detail-sheet {{
    position: absolute;
    top: 14px;
    right: 16px;
    width: 290px;
    background: rgba(8, 13, 24, 0.92);
    border: 1px solid rgba(255, 255, 255, 0.22);
    border-radius: 12px;
    padding: 14px;
    box-shadow: 0 12px 32px rgba(0,0,0,0.55);
    backdrop-filter: blur(12px);
    z-index: 20;
    display: none;
    animation: fadeIn 0.2s ease;
  }}
  @keyframes fadeIn {{ from {{ opacity: 0; transform: translateY(-4px); }} to {{ opacity: 1; transform: translateY(0); }} }}
  .detail-sheet h4 {{ font-size: 12px; font-family: monospace; letter-spacing: 0.06em; color: #93c5fd; margin-bottom: 6px; }}
  .detail-sheet p {{ font-size: 12.5px; color: #f8fafc; line-height: 1.5; margin-bottom: 8px; }}
  .detail-meta {{ font-size: 11px; color: #94a3b8; font-family: monospace; border-top: 1px solid rgba(255,255,255,0.1); padding-top: 6px; }}

  canvas {{ display: block; width: 100%; height: 100%; cursor: grab; }}
  canvas:active {{ cursor: grabbing; }}
</style>
</head>
<body>
  <div class="toolbar">
    <button class="tool-btn" onclick="shakeBubbles()">Disperse</button>
    <button class="tool-btn" onclick="tugRopes()">Cluster</button>
    <button class="tool-btn" onclick="floatDrift()">Drift</button>
    <button class="tool-btn" onclick="resetView()">Center</button>
  </div>

  <div class="legend">
    <span class="legend-item"><span class="legend-dot semantic"></span> Semantic</span>
    <span class="legend-item"><span class="legend-dot episodic"></span> Episodic</span>
    <span class="legend-item"><span class="legend-dot procedural"></span> Procedural</span>
    <span class="legend-item"><span class="legend-dot temporary"></span> Temporary</span>
  </div>

  <div class="detail-sheet" id="detailSheet">
    <div style="display:flex; justify-content:space-between; align-items:center;">
      <h4 id="detailType">MEMORY NODE</h4>
      <span style="cursor:pointer; color:#94a3b8; font-size:16px;" onclick="document.getElementById('detailSheet').style.display='none'">&times;</span>
    </div>
    <p id="detailContent"></p>
    <div class="detail-meta" id="detailMeta"></div>
  </div>

  <canvas id="bubbleCanvas"></canvas>

  <script>
    const data = {payload};
    const canvas = document.getElementById('bubbleCanvas');
    const ctx = canvas.getContext('2d');

    let width = canvas.width = window.innerWidth;
    let height = canvas.height = window.innerHeight;

    function syncDpr() {{
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = window.innerWidth;
      height = window.innerHeight;
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      canvas.style.width = width + 'px';
      canvas.style.height = height + 'px';
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }}
    syncDpr();
    window.addEventListener('resize', syncDpr);

    // White • Black • Navy Blue node palette
    const BUBBLE_COLORS = {{
      semantic:   {{ fill: '#070b14', ring: '#ffffff', core: '#ffffff', text: '#ffffff', code: 'SEM', glow: 'rgba(255,255,255,0.18)' }},
      episodic:   {{ fill: '#09152e', ring: '#3b82f6', core: '#60a5fa', text: '#e2e8f0', code: 'EPI', glow: 'rgba(59,130,246,0.24)' }},
      procedural: {{ fill: '#0d1b38', ring: '#93c5fd', core: '#93c5fd', text: '#f8fafc', code: 'PRO', glow: 'rgba(147,197,253,0.2)' }},
      temporary:  {{ fill: '#0b101b', ring: '#64748b', core: '#94a3b8', text: '#94a3b8', code: 'TMP', glow: 'rgba(100,116,139,0.16)' }}
    }};

    // Setup bubble nodes
    const cx = width / 2;
    const cy = height / 2;
    const rawNodes = data.nodes || [];
    const rawEdges = data.edges || [];

    let nodes = rawNodes.map((n, i) => {{
      const angle = (i / Math.max(1, rawNodes.length)) * Math.PI * 2;
      const dist = 110 + (i % 3) * 60;
      const typeKey = (n.type || 'semantic').toLowerCase();
      const style = BUBBLE_COLORS[typeKey] || BUBBLE_COLORS.semantic;
      return {{
        id: String(n.id || i),
        label: n.label || n.content || ('Memory ' + (i + 1)),
        type: typeKey,
        style: style,
        x: cx + Math.cos(angle) * dist + (Math.random() - 0.5) * 40,
        y: cy + Math.sin(angle) * dist + (Math.random() - 0.5) * 40,
        vx: (Math.random() - 0.5) * 0.8,
        vy: (Math.random() - 0.5) * 0.8,
        radius: 22 + (i % 3) * 3,
        phase: Math.random() * Math.PI * 2,
        floatSpeed: 0.02 + Math.random() * 0.015,
        spinDir: i % 2 === 0 ? 1 : -1,
        isDragging: false,
        raw: n
      }};
    }});

    // Setup rope edges
    let edges = rawEdges.map(e => ({{
      source: String(e.source),
      target: String(e.target),
      relationship: e.relationship || 'rope_tie',
      restLength: 135
    }}));

    // If no edges, synthesize organic rope ties between nearby bubbles!
    if (edges.length === 0 && nodes.length > 1) {{
      for (let i = 0; i < nodes.length - 1; i++) {{
        edges.push({{
          source: nodes[i].id,
          target: nodes[i + 1].id,
          relationship: 'connected_memory',
          restLength: 130
        }});
      }}
      if (nodes.length > 2) {{
        edges.push({{
          source: nodes[0].id,
          target: nodes[nodes.length - 1].id,
          relationship: 'associative_tie',
          restLength: 145
        }});
      }}
    }}

    let selectedBubble = null;
    let dragBubble = null;
    let dragOffsetX = 0;
    let dragOffsetY = 0;

    // Mouse / Touch handlers
    canvas.addEventListener('mousedown', (e) => {{
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;

      dragBubble = nodes.find(n => Math.abs(n.x - mx) <= 84 && Math.abs(n.y - my) <= 26);
      if (dragBubble) {{
        dragBubble.isDragging = true;
        dragOffsetX = mx - dragBubble.x;
        dragOffsetY = my - dragBubble.y;
        selectedBubble = dragBubble;
        showDetail(dragBubble);
      }}
    }});

    window.addEventListener('mousemove', (e) => {{
      if (dragBubble) {{
        const rect = canvas.getBoundingClientRect();
        dragBubble.x = e.clientX - rect.left - dragOffsetX;
        dragBubble.y = e.clientY - rect.top - dragOffsetY;
        dragBubble.vx = 0;
        dragBubble.vy = 0;
      }}
    }});

    window.addEventListener('mouseup', () => {{
      if (dragBubble) {{
        dragBubble.isDragging = false;
        dragBubble = null;
      }}
    }});

    function showDetail(b) {{
      const sheet = document.getElementById('detailSheet');
      document.getElementById('detailType').textContent = `${{b.type.toUpperCase()}} NODE`;
      document.getElementById('detailContent').textContent = b.label;
      const connected = edges.filter(e => e.source === b.id || e.target === b.id).length;
      document.getElementById('detailMeta').textContent = `ID: ${{b.id}} | Links: ${{connected}} | Type: ${{b.type.toUpperCase()}}`;
      sheet.style.display = 'block';
    }}

    // Toolbar functions
    window.shakeBubbles = function() {{
      nodes.forEach(n => {{
        n.vx += (Math.random() - 0.5) * 14;
        n.vy += (Math.random() - 0.5) * 14;
      }});
    }};

    window.tugRopes = function() {{
      edges.forEach(e => {{
        const s = nodes.find(n => n.id === e.source);
        const t = nodes.find(n => n.id === e.target);
        if (s && t) {{
          const dx = t.x - s.x;
          const dy = t.y - s.y;
          s.vx += dx * 0.08;
          s.vy += dy * 0.08;
          t.vx -= dx * 0.08;
          t.vy -= dy * 0.08;
        }}
      }});
    }};

    let floatActive = true;
    window.floatDrift = function() {{
      floatActive = !floatActive;
    }};

    window.resetView = function() {{
      nodes.forEach((n, i) => {{
        const angle = (i / Math.max(1, nodes.length)) * Math.PI * 2;
        n.x = width / 2 + Math.cos(angle) * 130;
        n.y = height / 2 + Math.sin(angle) * 130;
        n.vx = 0; n.vy = 0;
      }});
    }};

    // Main Physics & Render Animation Loop
    let time = 0;
    function animate() {{
      time += 0.02;
      ctx.clearRect(0, 0, width, height);

      // 1. Spring physics for ropes
      for (const edge of edges) {{
        const s = nodes.find(n => n.id === edge.source);
        const t = nodes.find(n => n.id === edge.target);
        if (!s || !t) continue;

        const dx = t.x - s.x;
        const dy = t.y - s.y;
        const dist = Math.hypot(dx, dy) || 1;
        const diff = dist - edge.restLength;
        const force = diff * 0.022; // spring constant

        const fx = (dx / dist) * force;
        const fy = (dy / dist) * force;

        if (!s.isDragging) {{ s.vx += fx; s.vy += fy; }}
        if (!t.isDragging) {{ t.vx -= fx; t.vy -= fy; }}
      }}

      // 2. Bubble-to-bubble collision bounce
      for (let i = 0; i < nodes.length; i++) {{
        for (let j = i + 1; j < nodes.length; j++) {{
          const a = nodes[i];
          const b = nodes[j];
          const dx = b.x - a.x;
          const dy = b.y - a.y;
          const dist = Math.hypot(dx, dy) || 1;
          const minDist = a.radius + b.radius + 12;

          if (dist < minDist) {{
            const overlap = (minDist - dist) * 0.5;
            const nx = dx / dist;
            const ny = dy / dist;

            if (!a.isDragging) {{ a.x -= nx * overlap; a.y -= ny * overlap; a.vx -= nx * 0.5; a.vy -= ny * 0.5; }}
            if (!b.isDragging) {{ b.x += nx * overlap; b.y += ny * overlap; b.vx += nx * 0.5; b.vy += ny * 0.5; }}
          }}
        }}
      }}

      // 3. Update position and float motion
      for (const node of nodes) {{
        if (!node.isDragging) {{
          if (floatActive) {{
            node.vy += Math.sin(time + node.phase) * 0.12;
            node.vx += Math.cos(time + node.phase) * 0.08;
          }}

          node.x += node.vx;
          node.y += node.vy;
          node.vx *= 0.92;
          node.vy *= 0.92;

          // Boundary bounce
          const pad = node.radius + 10;
          if (node.x < pad) {{ node.x = pad; node.vx *= -0.7; }}
          if (node.x > width - pad) {{ node.x = width - pad; node.vx *= -0.7; }}
          if (node.y < pad) {{ node.y = pad; node.vy *= -0.7; }}
          if (node.y > height - pad) {{ node.y = height - pad; node.vy *= -0.7; }}
        }}
      }}

      // 4. Clean Cubic Bezier Connectors
      edges.forEach((edge) => {{
        const s = nodes.find(n => n.id === edge.source);
        const t = nodes.find(n => n.id === edge.target);
        if (!s || !t) return;

        const isActive = selectedBubble && (edge.source === selectedBubble.id || edge.target === selectedBubble.id);
        const leftToRight = t.x >= s.x;
        const sx = leftToRight ? s.x + 84 : s.x - 84;
        const tx = leftToRight ? t.x - 84 : t.x + 84;
        const dx = Math.max(36, Math.abs(tx - sx) * 0.48);

        ctx.beginPath();
        ctx.moveTo(sx, s.y);
        ctx.bezierCurveTo(leftToRight ? sx + dx : sx - dx, s.y, leftToRight ? tx - dx : tx + dx, t.y, tx, t.y);
        ctx.strokeStyle = isActive ? '#ffffff' : 'rgba(148, 163, 184, 0.36)';
        ctx.lineWidth = isActive ? 1.8 : 1.2;
        ctx.stroke();
      }});

      // 5. Sleek Architectural Node Cards
      for (const node of nodes) {{
        const isSelected = selectedBubble && selectedBubble.id === node.id;
        const w = 168;
        const h = 52;
        const x0 = node.x - w / 2;
        const y0 = node.y - h / 2;

        ctx.fillStyle = '#0d121f';
        ctx.beginPath();
        ctx.roundRect(x0, y0, w, h, 8);
        ctx.fill();
        ctx.strokeStyle = isSelected ? '#ffffff' : 'rgba(255, 255, 255, 0.14)';
        ctx.lineWidth = isSelected ? 1.5 : 1;
        ctx.stroke();

        ctx.fillStyle = node.style.ring;
        ctx.beginPath();
        ctx.roundRect(x0 + 1, y0 + 9, 3, h - 18, 2);
        ctx.fill();

        ctx.font = '600 9px monospace';
        ctx.fillStyle = '#94a3b8';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'top';
        ctx.fillText(node.type.toUpperCase(), x0 + 12, y0 + 9);

        const shortLabel = node.label.length > 21 ? node.label.slice(0, 20) + '..' : node.label;
        ctx.font = '500 11.5px sans-serif';
        ctx.fillStyle = '#f8fafc';
        ctx.fillText(shortLabel, x0 + 12, y0 + 25);
      }}

      requestAnimationFrame(animate);
    }}

    animate();
  </script>
</body>
</html>"""
