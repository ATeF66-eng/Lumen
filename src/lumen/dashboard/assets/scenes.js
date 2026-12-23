// The 3D scenes in the page headers. They are decoration and never show data.
// Each scene draws one moment on a 2D canvas; effects.js decides when.
window.lumenScenes ??= (() => {
  const BLUE = "120,170,255", AMBER = "255,200,87", MINT = "143,227,208", PALE = "214,228,255";
  const TAU = Math.PI * 2;

  const project = (view, x, y, z) => {
    const cos = Math.cos(view.turn), sin = Math.sin(view.turn);
    const sideways = x * cos + z * sin, depth = z * cos - x * sin;
    const lift = Math.cos(view.tilt), lean = Math.sin(view.tilt);
    const height = y * lift - depth * lean, far = depth * lift + y * lean;
    const scale = 3.6 / (3.6 + far);
    return [view.x + sideways * scale * view.size, view.y - height * scale * view.size, scale];
  };
  const path = (pen, view, points, close) => {
    pen.beginPath();
    points.forEach((point, index) => {
      const [x, y] = project(view, ...point);
      if (index) pen.lineTo(x, y); else pen.moveTo(x, y);
    });
    if (close) pen.closePath();
  };
  const ring = (radius, y, steps = 40) => Array.from({ length: steps }, (_, index) => [
    Math.cos(index / steps * TAU) * radius, y, Math.sin(index / steps * TAU) * radius]);
  const floor = (pen, view, y) => {
    pen.lineWidth = 1;
    pen.strokeStyle = `rgba(${BLUE},.2)`;
    for (let line = -3; line <= 3; line += 1) {
      const at = line / 3 * 1.15;
      path(pen, view, [[at, y, -1.15], [at, y, 1.15]]);
      pen.stroke();
      path(pen, view, [[-1.15, y, at], [1.15, y, at]]);
      pen.stroke();
    }
  };

  const CORAL = "255,168,148";
  const line = (pen, view, points, color, alpha, width = 1, close = false, fill = 0) => {
    if (alpha <= 0) return;
    path(pen, view, points, close);
    if (fill > 0) {
      pen.fillStyle = `rgba(${color},${fill})`;
      pen.fill();
    }
    pen.strokeStyle = `rgba(${color},${Math.min(1, alpha)})`;
    pen.lineWidth = width;
    pen.stroke();
  };
  const dot = (pen, view, point, color, alpha, radius) => {
    if (alpha <= 0) return;
    const [x, y, scale] = project(view, ...point);
    pen.fillStyle = `rgba(${color},${Math.min(1, alpha)})`;
    pen.beginPath();
    pen.arc(x, y, radius * scale, 0, TAU);
    pen.fill();
  };
  // A circle around the given axis.
  const circle = ([x, y, z], radius, axis, steps = 40) => Array.from({ length: steps }, (_, index) => {
    const one = Math.cos(index / steps * TAU) * radius, two = Math.sin(index / steps * TAU) * radius;
    return { x: [x, y + one, z + two], y: [x + one, y, z + two], z: [x + one, y + two, z] }[axis];
  });
  const box = (pen, view, [x, y, z], [wide, high, deep], color, alpha, fill) => {
    const [r, t, b] = [x + wide, y + high, z + deep];
    for (const face of [
      [[x, y, b], [r, y, b], [r, t, b], [x, t, b]], [[x, y, z], [x, y, b], [x, t, b], [x, t, z]],
      [[r, y, z], [r, y, b], [r, t, b], [r, t, z]], [[x, t, z], [r, t, z], [r, t, b], [x, t, b]],
      [[x, y, z], [r, y, z], [r, t, z], [x, t, z]],
    ]) line(pen, view, face, color, alpha * .75, 1.3, true, fill * .6);
  };

  // A worker with helmet and vest, as points on simple rounded shapes.
  const worker = (() => {
    const points = [];
    const tube = (from, to, wide, deep, rows, around, color) => {
      for (let row = 0; row <= rows; row += 1) {
        const share = row / rows;
        for (let step = 0; step < around; step += 1) {
          const angle = (step + (row % 2) / 2) / around * TAU;
          points.push([
            from[0] + (to[0] - from[0]) * share + Math.cos(angle) * wide(share),
            from[1] + (to[1] - from[1]) * share,
            from[2] + (to[2] - from[2]) * share + Math.sin(angle) * deep(share),
            typeof color === "function" ? color(share) : color,
          ]);
        }
      }
    };
    const size = (value) => () => value;
    const dome = (share) => .155 * Math.sqrt(Math.max(0, 1 - share * share));
    tube([0, .62, 0], [0, .78, 0], (s) => .08 + .05 * s, (s) => .08 + .05 * s, 4, 14, PALE);
    tube([0, .8, 0], [0, .8, .02], size(.2), size(.22), 0, 34, AMBER);
    tube([0, .8, 0], [0, .97, 0], dome, dome, 6, 22, AMBER);
    tube([0, -.05, 0], [0, .55, 0], (s) => .19 + .07 * s, (s) => .12 + .03 * s, 13, 28,
      (s) => (Math.abs(s - .3) < .05 || Math.abs(s - .62) < .05 ? AMBER : MINT));
    for (const side of [-1, 1]) {
      tube([side * .3, .5, 0], [side * .37, .2, .02], size(.055), size(.055), 6, 9, BLUE);
      tube([side * .37, .2, .02], [side * .34, -.08, -.1], size(.045), size(.045), 6, 8, BLUE);
      tube([side * .1, -.08, 0], [side * .13, -.9, 0], (s) => .09 - .025 * s, (s) => .09 - .025 * s,
        15, 11, BLUE);
      tube([side * .13, -.93, -.04], [side * .13, -.93, -.05], size(.07), size(.12), 0, 14, PALE);
    }
    return points;
  })();

  const scenes = {
    worker(pen, view, time) {
      floor(pen, view, -.95);
      const scan = Math.sin(time * .9);
      for (const [x, y, z, color] of worker) {
        const [left, top, scale] = project(view, x, y, z);
        const near = Math.max(0, 1 - Math.abs(y - scan) * 7);
        pen.fillStyle = `rgba(${color},${Math.min(1, (scale - .7) * 1.6 + near * .6)})`;
        const dot = (1.3 + near * 1.2) * scale;
        pen.fillRect(left - dot / 2, top - dot / 2, dot, dot);
      }
      path(pen, view, ring(.55, scan), true);
      pen.strokeStyle = `rgba(${MINT},.75)`;
      pen.lineWidth = 1.5;
      pen.stroke();
      // Corner brackets, as Lumen draws them around a detected person.
      const wide = view.size * .62, high = view.size * 1.12, arm = view.size * .16;
      pen.strokeStyle = `rgba(${AMBER},.9)`;
      pen.lineWidth = 2;
      pen.beginPath();
      for (const [h, v] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
        const x = view.x + h * wide, y = view.y + v * high;
        pen.moveTo(x - h * arm, y);
        pen.lineTo(x, y);
        pen.lineTo(x, y - v * arm);
      }
      pen.stroke();
    },
    zones(pen, view, time) {
      floor(pen, view, -.45);
      const walk = [Math.cos(time * .7) * .72, Math.sin(time * .7) * .72];
      for (const [x, z, wide, deep, high, color] of [
        [-.95, -.95, .8, .7, .55, MINT], [.2, -.75, .8, .55, .4, BLUE], [-.35, .3, 1, .65, .75, AMBER],
      ]) {
        const inside = walk[0] > x && walk[0] < x + wide && walk[1] > z && walk[1] < z + deep;
        const base = [[x, z], [x + wide, z], [x + wide, z + deep], [x, z + deep]];
        const level = (y) => base.map(([left, back]) => [left, y, back]);
        pen.lineWidth = inside ? 2.2 : 1.2;
        pen.strokeStyle = `rgba(${color},${inside ? 1 : .6})`;
        pen.fillStyle = `rgba(${color},${inside ? .3 : .1})`;
        for (const y of [-.45, -.45 + high]) {
          path(pen, view, level(y), true);
          pen.fill();
          pen.stroke();
        }
        for (const [left, back] of base) {
          path(pen, view, [[left, -.45, back], [left, -.45 + high, back]]);
          pen.stroke();
        }
      }
      path(pen, view, [[walk[0], -.45, walk[1]], [walk[0], -.05, walk[1]]]);
      pen.strokeStyle = `rgba(${PALE},.9)`;
      pen.lineWidth = 3;
      pen.stroke();
      const [x, y, scale] = project(view, walk[0], .03, walk[1]);
      pen.fillStyle = `rgb(${AMBER})`;
      pen.beginPath();
      pen.arc(x, y, 5 * scale, 0, TAU);
      pen.fill();
    },
    network(pen, view, time) {
      const layers = [6, 9, 9, 5].map((count, layer) =>
        ring(count > 6 ? .72 : .45, 0, count).map(([a, , b]) => [(layer - 1.5) * .62, a, b]));
      for (let layer = 0; layer < 3; layer += 1) {
        layers[layer].forEach((from, index) => {
          for (const hop of [0, 2, 5]) {
            const to = layers[layer + 1][(index * 2 + hop) % layers[layer + 1].length];
            path(pen, view, [from, to]);
            pen.strokeStyle = `rgba(${BLUE},.2)`;
            pen.lineWidth = 1;
            pen.stroke();
            const share = (time * .45 + index * .37 + hop * .21 + layer * .33) % 1;
            if (hop) continue;
            const [x, y, scale] = project(view, ...from.map((at, axis) => at + (to[axis] - at) * share));
            pen.fillStyle = `rgba(${AMBER},${Math.sin(share * Math.PI)})`;
            pen.beginPath();
            pen.arc(x, y, 2.4 * scale, 0, TAU);
            pen.fill();
          }
        });
      }
      layers.flat().forEach((node, index) => {
        const [x, y, scale] = project(view, ...node);
        pen.fillStyle = `rgba(${index % 4 ? BLUE : MINT},${Math.min(1, scale)})`;
        pen.beginPath();
        pen.arc(x, y, 3.6 * scale, 0, TAU);
        pen.fill();
      });
    },
    signal(pen, view, time) {
      for (let line = 0; line < 6; line += 1) {
        const turn = line / 6 * Math.PI;
        path(pen, view, ring(.6, 0).map(([a, , b]) => [a * Math.cos(turn), b, a * Math.sin(turn)]), true);
        pen.strokeStyle = `rgba(${BLUE},.3)`;
        pen.lineWidth = 1;
        pen.stroke();
      }
      for (const y of [-.35, 0, .35]) {
        path(pen, view, ring(Math.sqrt(.36 - y * y), y), true);
        pen.stroke();
      }
      for (let wave = 0; wave < 3; wave += 1) {
        const share = (time * .3 + wave / 3) % 1;
        path(pen, view, ring(.6 + share * .85, 0), true);
        pen.strokeStyle = `rgba(${AMBER},${(1 - share) * .9})`;
        pen.lineWidth = 2.4 * (1 - share) + .4;
        pen.stroke();
      }
      for (let dot = 0; dot < 5; dot += 1) {
        const angle = dot * 2.4, high = Math.sin(dot * 1.7) * .42, wide = Math.sqrt(.36 - high * high);
        const [x, y, scale] = project(view, Math.cos(angle) * wide, high, Math.sin(angle) * wide);
        const beat = .5 + .5 * Math.sin(time * 2 + dot * 1.3);
        pen.fillStyle = `rgba(${MINT},${.4 + beat * .6})`;
        pen.beginPath();
        pen.arc(x, y, (2 + beat * 2) * scale, 0, TAU);
        pen.fill();
      }
    },

    // Live Monitoring: a camera whose view sweeps over people on the floor.
    camera(pen, view, time) {
      floor(pen, view, -.7);
      const sweep = Math.sin(time * .6) * .28;
      const eye = [-.72, .52, 0];
      const area = [[-.15, -.55], [.95, -.62], [.95, .62], [-.15, .55]]
        .map(([x, z]) => [x + Math.abs(sweep) * .2, -.7, z + sweep]);
      line(pen, view, area, MINT, .8, 1.5, true, .16);
      for (const corner of area) line(pen, view, [eye, corner], MINT, .35);
      for (let index = 0; index < 3; index += 1) {
        const x = .05 + index * .36, z = Math.sin(time * .5 + index * 2.2) * .5;
        line(pen, view, [[x, -.7, z], [x, -.34, z]], PALE, .95, 4);
        dot(pen, view, [x, -.26, z], AMBER, 1, 4.5);
        line(pen, view, [[x - .11, -.7, z], [x - .11, -.16, z], [x + .11, -.16, z], [x + .11, -.7, z]],
          AMBER, .8, 1.2, true);
      }
      box(pen, view, [-1.02, .42, -.13], [.34, .24, .26], BLUE, .9, .35);
      line(pen, view, circle([-.67, .53, 0], .1, "x"), PALE, .9, 2, true, .3);
      line(pen, view, [[-.85, .66, 0], [-.85, .95, 0]], BLUE, .8, 3);
      dot(pen, view, [-.98, .72, 0], CORAL, .5 + .5 * Math.sin(time * 4), 3.5);
    },

    // Detection & Tracking: a walking skeleton with its box and the path it took.
    skeleton(pen, view, time) {
      floor(pen, view, -.92);
      const step = Math.sin(time * 3), lift = Math.abs(Math.cos(time * 3)) * .03;
      const joint = (x, y, z) => [x, y + lift, z];
      const neck = joint(0, .52, 0), hip = joint(0, -.02, 0);
      const limbs = [[neck, hip]];
      const joints = [neck, hip];
      for (const side of [-1, 1]) {
        const swing = step * side;
        const shoulder = joint(side * .2, .48, 0), elbow = joint(side * .27, .22, swing * .14);
        const wrist = joint(side * .25, .02, swing * .3 - .06);
        const top = joint(side * .11, -.04, 0), knee = joint(side * .12, -.46, -swing * .2 - .05);
        const ankle = joint(side * .12, -.88, -swing * .34 + .04);
        limbs.push([neck, shoulder], [shoulder, elbow], [elbow, wrist], [hip, top], [top, knee], [knee, ankle]);
        joints.push(shoulder, elbow, wrist, top, knee, ankle);
      }
      for (let mark = 1; mark < 9; mark += 1) {
        dot(pen, view, [Math.sin(mark * .5 - time) * .12, -.92, mark * .13], AMBER, 1 - mark / 9, 3);
      }
      for (const limb of limbs) line(pen, view, limb, BLUE, .95, 3);
      line(pen, view, circle(joint(0, .72, 0), .12, "z"), PALE, .95, 2.5, true, .25);
      for (const point of joints) dot(pen, view, point, MINT, 1, 3.6);
      box(pen, view, [-.42, -.92, -.36], [.84, 1.84, .72], AMBER, .55, 0);
    },

    // Events & Review: cards come forward and get a decision.
    cards(pen, view, time) {
      const colors = [MINT, CORAL, MINT, AMBER];
      [0, 1, 2, 3].map((index) => ({ index, share: (time * .16 + index / 4) % 1 }))
        .sort((one, two) => one.share - two.share)
        .forEach(({ index, share }) => {
          const leave = Math.max(0, (share - .8) / .2), color = colors[index];
          const z = .95 - Math.min(share, .8) * 1.7, x = -.62 + leave * .9, y = -.42 - leave * .1;
          const fade = Math.min(1, share * 6) * (1 - leave);
          const at = (h, v) => [x + h, y + v, z];
          line(pen, view, [at(0, 0), at(1.24, 0), at(1.24, .84), at(0, .84)], BLUE, .9 * fade, 1.6, true, .3 * fade);
          line(pen, view, [at(.1, .3), at(.54, .3), at(.54, .72), at(.1, .72)], PALE, .7 * fade, 1.2, true, .2 * fade);
          line(pen, view, [at(.66, .64), at(1.12, .64)], PALE, .9 * fade, 3);
          line(pen, view, [at(.66, .5), at(.98, .5)], PALE, .5 * fade, 3);
          if (share < .55) return;
          const drawn = Math.min(1, (share - .55) / .12), seal = at(.9, .22);
          line(pen, view, circle(seal, .15 * drawn, "z"), color, fade, 2, true, .5 * fade);
          const mark = color === CORAL
            ? [[[-.06, .06], [.06, -.06]], [[-.06, -.06], [.06, .06]]] : [[[-.07, 0], [-.02, -.05], [.07, .06]]];
          for (const part of mark) {
            line(pen, view, part.map(([h, v]) => [seal[0] + h * drawn, seal[1] + v * drawn, z]), PALE, fade, 2.6);
          }
        });
    },

    // Analytics & Reports: a moving surface. It is not a chart of anything.
    surface(pen, view, time) {
      const count = 13;
      const height = (x, z) => Math.sin(x * 2.6 + time) * .2 + Math.cos(z * 3.1 - time * .7) * .16 - .1;
      const spot = (column, row) => {
        const x = (column / (count - 1) - .5) * 2.2, z = (row / (count - 1) - .5) * 2.2;
        return [x, height(x, z), z];
      };
      for (let one = 0; one < count; one += 1) {
        const across = [], along = [];
        for (let two = 0; two < count; two += 1) {
          across.push(spot(two, one));
          along.push(spot(one, two));
        }
        line(pen, view, across, BLUE, .5);
        line(pen, view, along, BLUE, .28);
      }
      for (let index = 0; index < count * count; index += 1) {
        const point = spot(index % count, Math.floor(index / count));
        dot(pen, view, point, point[1] > .2 ? AMBER : MINT, .35 + Math.max(0, point[1]) * 1.8, 1.6);
      }
    },

    // System Health: a heartbeat that runs around a ring.
    pulse(pen, view, time) {
      const count = 120, radius = .92;
      const beat = (angle) => {
        const gap = ((angle - time * 1.6) % TAU + TAU) % TAU;
        const bump = (at, width, size) => size * Math.exp(-(((gap - at) / width) ** 2));
        return bump(5.9, .05, .62) - bump(5.75, .05, .22) - bump(6.05, .06, .3) + bump(5.4, .12, .1);
      };
      for (const y of [-.62, -.5]) line(pen, view, circle([0, y, 0], radius, "y"), BLUE, .3, 1, true);
      for (let index = 0; index < count; index += 1) {
        const from = index / count * TAU, to = (index + 1) / count * TAU;
        const age = ((from - time * 1.6) % TAU + TAU) % TAU / TAU;
        line(pen, view, [from, to].map((angle) =>
          [Math.cos(angle) * radius, beat(angle), Math.sin(angle) * radius]), MINT, .15 + age * .85, 1 + age * 2);
      }
      const lead = time * 1.6, glow = .75 + .25 * Math.sin(time * 5);
      dot(pen, view, [Math.cos(lead) * radius, beat(lead), Math.sin(lead) * radius], AMBER, 1, 5);
      box(pen, view, [-.24, -.3, -.24], [.48, .48, .48], BLUE, .9, .22);
      line(pen, view, [[-.12, -.06, -.25], [.12, -.06, -.25]], MINT, glow, 4);
      line(pen, view, [[0, -.18, -.25], [0, .06, -.25]], MINT, glow, 4);
    },

    // Settings & Access: two gears that drive each other, and a lock.
    gears(pen, view, time) {
      const gear = (middle, radius, teeth, turn, color) => {
        const outline = [];
        for (let index = 0; index < teeth * 4; index += 1) {
          const angle = index / (teeth * 4) * TAU + turn, reach = index % 4 < 2 ? radius : radius * .8;
          outline.push([middle[0] + Math.cos(angle) * reach, middle[1] + Math.sin(angle) * reach]);
        }
        for (const z of [.12, -.12]) {
          line(pen, view, outline.map(([x, y]) => [x, y, z]), color, z > 0 ? .4 : .95, 1.6, true, .16);
          line(pen, view, circle([...middle, z], radius * .34, "z"), color, .8, 1.4, true);
        }
        outline.forEach(([x, y], index) => {
          if (index % 2) line(pen, view, [[x, y, -.12], [x, y, .12]], color, .4);
        });
      };
      gear([-.36, .18], .6, 12, time * .5, BLUE);
      gear([.54, -.3], .42, 8, -time * .75 + .2, AMBER);
      line(pen, view, circle([.62, .56, 0], .13, "z").slice(0, 21), PALE, .9, 3);
      box(pen, view, [.44, .26, -.07], [.36, .3, .14], MINT, .95, .3);
      dot(pen, view, [.62, .41, -.08], PALE, 1, 3);
    },

    // Upload & Run: film frames travel into the analysis cube.
    film(pen, view, time) {
      const size = .34 + .015 * Math.sin(time * 4);
      for (let index = 0; index < 5; index += 1) {
        const share = (time * .16 + index / 5) % 1, x = -1.35 + share * 1.75;
        const fade = Math.min(1, share * 5, (1 - share) * 5);
        line(pen, view, [[x, -.32, -.42], [x, .32, -.42], [x, .32, .42], [x, -.32, .42]], PALE, fade, 1.6, true,
          .16 * fade);
        line(pen, view, [[x, -.13, -.1], [x, .13, -.1], [x, 0, .14]], AMBER, fade, 1.5, true, .7 * fade);
        for (const y of [-.26, .26]) {
          for (let hole = -3; hole <= 3; hole += 1) dot(pen, view, [x, y, hole * .12], BLUE, fade * .9, 1.4);
        }
      }
      box(pen, view, [.62 - size, -size, -size], [size * 2, size * 2, size * 2], BLUE, .95, .22);
      box(pen, view, [.62 - .15, -.15, -.15], [.3, .3, .3], MINT, .6 + .4 * Math.sin(time * 4), .4);
    },

    // Draw Zones: a pencil outlines an area, then it rises.
    pencil(pen, view, time) {
      floor(pen, view, -.5);
      const corners = [[-.75, -.45], [.15, -.75], [.8, -.1], [.35, .65], [-.6, .5]];
      const cycle = time * .17 % 1, traced = Math.min(1, cycle / .6) * corners.length;
      const rise = Math.max(0, Math.min(1, (cycle - .62) / .12)) * .42;
      const fade = cycle > .92 ? (1 - cycle) / .08 : 1;
      const spot = (at) => {
        const from = corners[Math.floor(at) % corners.length], to = corners[(Math.floor(at) + 1) % corners.length];
        const share = at % 1;
        return [from[0] + (to[0] - from[0]) * share, -.5, from[1] + (to[1] - from[1]) * share];
      };
      const done = corners.slice(0, Math.min(corners.length, Math.floor(traced) + 1)).map(([x, z]) => [x, -.5, z]);
      const closed = traced >= corners.length;
      line(pen, view, closed ? done : [...done, spot(traced)], AMBER, fade, 2.6, closed, closed ? .22 * fade : 0);
      done.forEach((point) => dot(pen, view, point, PALE, fade, 4));
      if (rise) {
        line(pen, view, done.map(([x, y, z]) => [x, y + rise, z]), MINT, fade, 2, true, .22 * fade);
        done.forEach(([x, y, z]) => line(pen, view, [[x, y, z], [x, y + rise, z]], MINT, .7 * fade, 1.4));
      }
      const [x, y, z] = closed ? [corners[0][0], -.5 + rise + .12, corners[0][1]] : spot(traced);
      line(pen, view, [[x, y, z], [x + .06, y + .14, z]], PALE, fade, 3);
      line(pen, view, [[x + .06, y + .14, z], [x + .26, y + .66, z]], AMBER, fade, 7);
      line(pen, view, [[x + .26, y + .66, z], [x + .29, y + .74, z]], CORAL, fade, 7);
    },

    // Camera Wall: a curved wall of screens.
    screens(pen, view, time) {
      for (let row = 0; row < 2; row += 1) {
        for (let column = 0; column < 3; column += 1) {
          const index = row * 3 + column, middle = (column - 1) * .62;
          const at = (h, v) => {
            const angle = middle + (h - .5) * .56;
            return [Math.sin(angle) * 1.25, (row ? -.72 : .08) + v * .64, .75 - Math.cos(angle) * -.75 - .75];
          };
          const live = Math.floor(time * .8) % 6 === index, color = live ? AMBER : BLUE;
          line(pen, view, [at(0, 0), at(1, 0), at(1, 1), at(0, 1)], color, .95, live ? 2.4 : 1.4, true, live ? .3 : .16);
          const walk = .2 + .6 * (.5 + .5 * Math.sin(time * .7 + index * 1.7));
          line(pen, view, [at(walk, .16), at(walk, .52)], PALE, .9, 3);
          dot(pen, view, at(walk, .66), MINT, 1, 3);
          const scan = (time * .5 + index * .23) % 1;
          line(pen, view, [at(.03, scan), at(.97, scan)], MINT, .3);
          dot(pen, view, at(.9, .87), CORAL, .5 + .5 * Math.sin(time * 4 + index), 2);
        }
      }
    },

    // Alert Center: a ringing bell.
    bell(pen, view, time) {
      const swing = Math.sin(time * 5) * .3 * (.35 + .65 * Math.max(0, Math.sin(time * .9)));
      const hang = ([x, y, z]) => {
        const down = y - .72;
        return [x * Math.cos(swing) - down * Math.sin(swing), .72 + x * Math.sin(swing) + down * Math.cos(swing), z];
      };
      const shape = [[.04, .66], [.2, .6], [.3, .4], [.34, .1], [.42, -.16], [.6, -.34]];
      for (const [radius, y] of shape) line(pen, view, circle([0, y, 0], radius, "y").map(hang), AMBER, .8, 1.5, true, .06);
      for (let index = 0; index < 14; index += 1) {
        const angle = index / 14 * TAU;
        line(pen, view, shape.map(([radius, y]) => hang([Math.cos(angle) * radius, y, Math.sin(angle) * radius])),
          AMBER, .45, 1.1);
      }
      line(pen, view, circle([0, .76, 0], .08, "z"), PALE, .9, 2.4, true);
      dot(pen, view, hang([-swing * .4, -.46, 0]), PALE, 1, 6);
      for (const side of [-1, 1]) {
        for (let wave = 0; wave < 3; wave += 1) {
          const share = (time * .7 + wave / 3) % 1, reach = .72 + share * .4;
          line(pen, view, Array.from({ length: 9 }, (_, index) => {
            const angle = (index / 8 - .5) * 1.1;
            return [side * Math.cos(angle) * reach, Math.sin(angle) * reach + .05, 0];
          }), CORAL, 1 - share, 2.4);
        }
      }
    },

    // Feature Map: a board of blocks that rise in turn.
    blocks(pen, view, time) {
      const colors = [BLUE, MINT, BLUE, AMBER, BLUE, CORAL];
      const spots = [];
      for (let row = 0; row < 4; row += 1) for (let column = 0; column < 4; column += 1) spots.push([row, column]);
      const depth = ([row, column]) => (row - 1.5) * Math.cos(view.turn) - (column - 1.5) * Math.sin(view.turn);
      spots.sort((one, two) => depth(two) - depth(one)).forEach(([row, column]) => {
        const high = .12 + .5 * Math.max(0, Math.sin(time * 1.1 - (row + column) * .75));
        box(pen, view, [column * .46 - .9, -.45, row * .46 - .9], [.4, high, .4],
          colors[(row * 5 + column * 3) % 6], .9, .26);
      });
    },

    // Assistant: two speech bubbles in conversation.
    bubbles(pen, view, time) {
      const bubble = (left, low, wide, high, z, color, tail) => {
        const round = .13, outline = [];
        for (const [x, y, start] of [[left + wide - round, low + round, -.25], [left + wide - round, low + high - round, 0],
          [left + round, low + high - round, .25], [left + round, low + round, .5]]) {
          for (let step = 0; step <= 5; step += 1) {
            const angle = (start + step / 20) * TAU;
            outline.push([x + Math.cos(angle) * round, y + Math.sin(angle) * round]);
          }
        }
        outline.push([tail, low], [tail - .04, low - .18], [tail + .16, low]);
        for (const deep of [z + .1, z]) line(pen, view, outline.map(([x, y]) => [x, y, deep]), color, deep > z ? .35 : .95, 1.8, true, .2);
      };
      const float = Math.sin(time * 1.2) * .04;
      bubble(-1, .06 + float, 1.24, .66, .25, BLUE, -.72);
      line(pen, view, [[-.82, .52 + float, .24], [.02, .52 + float, .24]], PALE, .9, 4);
      line(pen, view, [[-.82, .34 + float, .24], [-.3, .34 + float, .24]], PALE, .6, 4);
      bubble(-.22, -.72 - float, 1.2, .56, -.25, MINT, .62);
      for (let index = 0; index < 3; index += 1) {
        const hop = Math.max(0, Math.sin(time * 4 - index * .7)) * .1;
        dot(pen, view, [.16 + index * .22, -.46 - float + hop, -.26], AMBER, 1, 5);
      }
    },

    // Workers: a tag card with a printed code, read by a scan line.
    tag(pen, view, time) {
      const at = (x, y, z = -.05) => [x, y, z];
      line(pen, view, [at(-.3, 1.1, 0), at(0, .72, 0), at(.3, 1.1, 0)], BLUE, .8, 4);
      box(pen, view, [-.52, -.82, -.04], [1.04, 1.46, .08], PALE, .95, .12);
      line(pen, view, [at(-.1, .54), at(.1, .54)], PALE, .9, 4);
      const cells = ["110100", "101101", "011011", "100110", "111001", "010111"];
      const scan = .5 + .5 * Math.sin(time * 1.4);
      cells.forEach((row, down) => [...row].forEach((cell, across) => {
        if (cell === "0") return;
        const x = -.36 + across * .12, y = .3 - down * .12;
        const near = Math.max(0, 1 - Math.abs(down / 5 - scan) * 4);
        line(pen, view, [at(x, y), at(x + .11, y), at(x + .11, y - .11), at(x, y - .11)], near > .3 ? MINT : BLUE,
          .5 + near * .5, .6, true, .55 + near * .45);
      }));
      line(pen, view, [at(-.36, -.56), at(.36, -.56)], PALE, .8, 4);
      line(pen, view, [at(-.36, -.69), at(.08, -.69)], PALE, .45, 4);
      line(pen, view, [at(-.62, .36 - scan * .78, -.07), at(.62, .36 - scan * .78, -.07)], AMBER, .95, 2.4);
    },
  };

  // How far each scene leans toward the viewer. Scenes in SPIN turn all the way around. The others sway,
  // because they have a front that must stay readable.
  const TILT = {
    zones: .55, network: .2, signal: .35, camera: .35, surface: .5, pulse: .4, film: .3, pencil: .6,
    blocks: .6, gears: .15, screens: .1, bell: .15, skeleton: .15, cards: .22, tag: .08, bubbles: .08,
  };
  const SPIN = new Set(["zones", "network", "signal", "surface", "pulse", "blocks"]);
  const START = { camera: -.35, film: -.8, cards: -.45 };
  const SIZE = { surface: .8, blocks: .78, zones: .85, film: .92 };

  return (canvas, pen, time, pointer) => {
    const wide = canvas.clientWidth, high = canvas.clientHeight;
    const name = canvas.dataset.scene in scenes ? canvas.dataset.scene : "worker";
    const turn = SPIN.has(name) ? time * .45 : (START[name] ?? 0) + Math.sin(time * .5) * (name === "worker" ? .75 : .35);
    scenes[name](pen, {
      x: wide / 2, y: high / 2, tilt: TILT[name] ?? .12, turn: turn + pointer * .9,
      size: Math.min(high / (name === "worker" ? 2.45 : 2.2), wide / 2.6) * (SIZE[name] ?? 1),
    }, time);
  };
})();
