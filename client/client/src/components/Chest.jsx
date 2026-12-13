import { useId } from 'react';

// Ramani ya Kifua: a modern mannequin seen from behind, with glass lungs and the four
// listening spots. Used as the recorder (tap a spot) and as the result map.
//
// spot states: done | rec | next | todo | redo | clear | cr | wh | crwh | none

export const SPOT_XY = { 1: [90, 142], 2: [150, 142], 3: [86, 220], 4: [154, 220] };

const PEN = '#6A2C91';
const INK = '#121C33';
const WHITE = '#FFFFFF';
const MUTED = '#4E5870';
const PINK = '#F2A7C0';
const PINK_INK = '#7A0E33';
const SHADE = '#8E85A0';

const HEAD = 'M120 6 C142 6 154 22 154 44 C154 66 140 82 120 82 C100 82 86 66 86 44 C86 22 98 6 120 6 Z';
const NECK = 'M108 72 C109 80 108 88 104 94 L136 94 C132 88 131 80 132 72 Z';
const TORSO = 'M104 90 C94 96 76 98 66 104 C56 110 54 122 56 138 C58 170 60 214 62 250 C63 272 66 296 72 312 '
  + 'L168 312 C174 296 177 272 178 250 C180 214 182 170 184 138 C186 122 184 110 174 104 C164 98 146 96 136 90 Z';
const ARM_L = 'M60 106 C46 110 38 122 37 140 L34 238 C33 254 38 264 46 264 C54 264 57 254 56 240 L58 150 C58 130 60 116 60 106 Z';
const ARM_R = 'M180 106 C194 110 202 122 203 140 L206 238 C207 254 202 264 194 264 C186 264 183 254 184 240 L182 150 C182 130 180 116 180 106 Z';
const LUNGS = 'M111 110 C92 110 70 128 66 166 C62 204 66 240 76 256 C88 266 104 262 111 252 Z '
  + 'M129 110 C148 110 170 128 174 166 C178 204 174 240 164 256 C152 266 136 262 129 252 Z';
const AIRWAYS = 'M115 70 L115 104 C115 108 112 110 108 113 M125 70 L125 104 C125 108 128 110 132 113 '
  + 'M108 113 C98 124 92 150 90 176 M108 113 C102 140 100 170 98 196 M132 113 C142 124 148 150 150 176 M132 113 C138 140 140 170 142 196';

// A closed ring whose radius follows the sound level: the "ink" drawn while a spot records.
function inkRing(cx, cy, r, levels) {
  const n = 72;
  const pts = [];
  for (let i = 0; i <= n; i += 1) {
    const a = (2 * Math.PI * i) / n;
    const lv = levels?.length ? levels[(i * 7) % levels.length] : pseudo(i);
    const k = r + 13 * (0.15 + lv * 0.85) * (i % 2 ? 1 : 0.45);
    pts.push(`${(cx + k * Math.cos(a)).toFixed(1)} ${(cy + k * Math.sin(a)).toFixed(1)}`);
  }
  return `M${pts.join(' L')} Z`;
}

function pseudo(i) {
  const x = Math.sin(i * 12.9898) * 43758.5453;
  return x - Math.floor(x);
}

function Spot({ n, state, levels, onPress, label }) {
  const [x, y] = SPOT_XY[n];
  const interactive = Boolean(onPress);
  const body = [];
  if (state === 'done') {
    body.push(<circle key="c" cx={x} cy={y} r="17" fill={PEN} />);
    body.push(<path key="t" d={`M${x - 8} ${y} L${x - 2} ${y + 6} L${x + 9} ${y - 6}`} fill="none" stroke={WHITE} strokeWidth="3.2" strokeLinecap="round" strokeLinejoin="round" />);
  } else if (state === 'rec') {
    body.push(<circle key="g" cx={x} cy={y} r="30" fill={PEN} opacity=".12" />);
    body.push(<path key="i" d={inkRing(x, y, 22, levels)} fill="none" stroke={PEN} strokeWidth="1.6" strokeLinejoin="round" />);
    body.push(<circle key="c" cx={x} cy={y} r="16" fill={WHITE} stroke={PEN} strokeWidth="3" />);
    body.push(<text key="n" x={x} y={y + 6} fontSize="17" fontWeight="800" fill={PEN} textAnchor="middle">{n}</text>);
  } else if (state === 'next' || state === 'todo') {
    const next = state === 'next';
    body.push(<circle key="c" cx={x} cy={y} r="16" fill={WHITE} stroke={next ? INK : MUTED} strokeWidth="2" strokeDasharray="4 3" />);
    body.push(<text key="n" x={x} y={y + 6} fontSize="16" fontWeight="600" fill={next ? INK : MUTED} textAnchor="middle">{n}</text>);
  } else if (state === 'redo') {
    body.push(<circle key="c" cx={x} cy={y} r="16" fill={WHITE} stroke={PEN} strokeWidth="2.5" strokeDasharray="5 4" />);
  } else if (state === 'clear') {
    body.push(<circle key="c" cx={x} cy={y} r="16" fill={WHITE} stroke={PEN} strokeWidth="2.5" />);
  } else if (state === 'none') {
    body.push(<circle key="c" cx={x} cy={y} r="6" fill={MUTED} opacity=".35" />);
  }
  if (state === 'cr' || state === 'crwh') {
    body.push(<path key="x" d={`M${x - 11} ${y - 11} L${x + 11} ${y + 11} M${x + 11} ${y - 11} L${x - 11} ${y + 11}`} stroke={PEN} strokeWidth="4.5" strokeLinecap="round" />);
  }
  if (state === 'wh' || state === 'crwh') {
    const dy = state === 'wh' ? 0 : 22;
    const yy = y + dy;
    body.push(<path key="w" d={`M${x - 19} ${yy} C${x - 15} ${yy - 9} ${x - 11} ${yy - 9} ${x - 7} ${yy} S${x + 1} ${yy + 9} ${x + 5} ${yy} S${x + 13} ${yy - 9} ${x + 19} ${yy}`} fill="none" stroke={PEN} strokeWidth="4" strokeLinecap="round" />);
  }
  if (!interactive) return <g>{body}</g>;
  const press = () => onPress(n);
  return (
    <g
      role="button"
      tabIndex={0}
      aria-label={label}
      className="chest-spot"
      onClick={press}
      onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); press(); } }}
    >
      <circle cx={x} cy={y} r="28" fill="transparent" />
      {body}
    </g>
  );
}

export default function Chest({
  width = 240, spots = {}, notes = [], stridor = false, labels = null, bg = 'var(--paper)',
  levels = null, onSpot = null, spotLabel = null, aria = 'Back of the chest', className = '',
}) {
  const u = useId().replace(/:/g, '');
  const height = Math.round((width * 320) / 240);
  return (
    <svg
      viewBox="0 0 240 320"
      width={width}
      height={height}
      role={onSpot ? 'group' : 'img'}
      aria-label={aria}
      className={`chest ${className}`}
      style={{ display: 'block', overflow: 'visible', maxWidth: '100%', height: 'auto' }}
    >
      <defs>
        <linearGradient id={`${u}b`} x1="0" x2="1" y1="0" y2="0">
          <stop offset="0" stopColor="#ABA3BA" /><stop offset=".3" stopColor="#DDD7E4" />
          <stop offset=".55" stopColor="#E9E4EF" /><stop offset="1" stopColor="#ABA3BA" />
        </linearGradient>
        <linearGradient id={`${u}a`} x1="0" x2="1">
          <stop offset="0" stopColor="#A39AB3" /><stop offset=".6" stopColor="#DAD4E2" /><stop offset="1" stopColor="#B9B1C6" />
        </linearGradient>
        <radialGradient id={`${u}h`} cx=".42" cy=".36" r=".7">
          <stop offset="0" stopColor="#F1EDF5" /><stop offset=".7" stopColor="#CFC8DA" /><stop offset="1" stopColor="#A9A0B8" />
        </radialGradient>
        <linearGradient id={`${u}l`} x1="0" x2="0" y1="0" y2="1">
          <stop offset="0" stopColor="#FBF7FD" /><stop offset="1" stopColor="#E6D7F1" />
        </linearGradient>
        <linearGradient id={`${u}f`} x1="0" x2="0" y1="0" y2="1">
          <stop offset=".72" stopColor="#fff" /><stop offset="1" stopColor="#000" />
        </linearGradient>
        <mask id={`${u}m`}><rect x="-20" y="-20" width="280" height="340" fill={`url(#${u}f)`} /></mask>
        <radialGradient id={`${u}g`} cx=".5" cy=".5" r=".5">
          <stop offset="0" stopColor={PEN} stopOpacity=".16" /><stop offset="1" stopColor={PEN} stopOpacity="0" />
        </radialGradient>
      </defs>
      <ellipse cx="120" cy="170" rx="128" ry="150" fill={`url(#${u}g)`} />
      <g mask={`url(#${u}m)`}>
        <path d={ARM_L} fill={`url(#${u}a)`} />
        <path d={ARM_R} fill={`url(#${u}a)`} />
        <path d={TORSO} fill={`url(#${u}b)`} />
        <path d="M56.5 150 C58 190 60 222 62 250 L64 280 M183.5 150 C182 190 180 222 178 250 L176 280" fill="none" stroke={bg} strokeWidth="3.2" strokeLinecap="round" />
        <path d="M66 108 C82 104 100 106 106 112 L99 170 C86 164 72 142 66 108 Z M174 108 C158 104 140 106 134 112 L141 170 C154 164 168 142 174 108 Z" fill={SHADE} opacity=".14" />
        <path d="M120 98 L120 300" stroke={SHADE} strokeWidth="3" opacity=".25" strokeLinecap="round" />
      </g>
      <path d={NECK} fill={`url(#${u}b)`} />
      <path d={HEAD} fill={`url(#${u}h)`} />
      <path d={LUNGS} fill={`url(#${u}l)`} fillOpacity=".96" stroke={PEN} strokeOpacity=".45" strokeWidth="1.3" />
      <path d="M100 122 C86 128 76 144 73 164 M140 122 C154 128 164 144 167 164" fill="none" stroke={WHITE} strokeWidth="4" strokeLinecap="round" opacity=".9" />
      <path d={AIRWAYS} fill="none" stroke={PEN} strokeWidth="1.2" opacity=".28" strokeLinecap="round" />

      {[1, 2, 3, 4].map((n) => (spots[n] ? (
        <Spot
          key={n}
          n={n}
          state={spots[n]}
          levels={levels}
          onPress={onSpot}
          label={spotLabel ? spotLabel(n) : undefined}
        />
      ) : null))}

      {stridor && (
        <g>
          <circle cx="120" cy="86" r="18" fill={PINK} />
          <circle cx="120" cy="86" r="24" fill="none" stroke={PINK_INK} strokeWidth="1.5" opacity=".6" />
          <path d="M108 86 L111 80 L114 92 L117 78 L120 94 L123 78 L126 92 L129 80 L132 86" fill="none" stroke={PINK_INK} strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
        </g>
      )}

      {notes.map((nt) => (
        <text
          key={`${nt.x}-${nt.y}-${nt.text}`}
          x={nt.x}
          y={nt.y}
          fontSize={nt.size || 21}
          fill={nt.color || PEN}
          textAnchor={nt.anchor || 'middle'}
          stroke={bg}
          strokeWidth="5"
          strokeLinejoin="round"
          paintOrder="stroke"
          className="hand"
        >
          {nt.text}
        </text>
      ))}

      {labels && (
        <>
          <text x="34" y="316" fontSize="10" fill={MUTED}>{labels[0]}</text>
          <text x="206" y="316" fontSize="10" fill={MUTED} textAnchor="end">{labels[1]}</text>
        </>
      )}
    </svg>
  );
}

// Handwritten notes for a result map: where crackles, wheeze, unusable spots and stridor are.
export function resultNotes(states, stridor, t) {
  const where = (...wanted) => Object.entries(states).filter(([, v]) => wanted.includes(v)).map(([k]) => Number(k));
  const cr = where('cr', 'crwh');
  const wh = where('wh', 'crwh');
  const redo = where('redo');
  const notes = [];
  if (cr.length) notes.push({ x: 120, y: cr.every((n) => n >= 3) ? 310 : 102, text: t('annoCrackles') });
  if (wh.length) notes.push({ x: 120, y: wh.every((n) => n <= 2) ? 182 : 300, text: t('annoWheeze') });
  if (redo.length) {
    const [x, y] = SPOT_XY[redo[0]];
    const right = x > 120;
    notes.push({ x: right ? x + 22 : x - 22, y: y - 22, text: t('annoRedo'), anchor: right ? 'start' : 'end', size: 19 });
  }
  if (stridor) notes.push({ x: 148, y: 72, text: t('annoStridor'), color: PINK_INK, anchor: 'start' });
  const anyHeard = Object.values(states).some((v) => v !== 'none' && v !== 'redo');
  if (!cr.length && !wh.length && !stridor && anyHeard) notes.push({ x: 120, y: 310, text: t('annoClear') });
  const lines = new Set();
  return notes.filter((n) => (lines.has(n.y) ? false : lines.add(n.y)));
}
