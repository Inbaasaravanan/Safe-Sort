/**
 * Shared SVG bounding-box overlay for multi-object biomedical waste inspection
 * across operator results and supervisor review screens.
 */
export function BoundingBoxOverlay({
  objects = [],
  width,
  height,
  selectedObjectNumber = null,
  onSelectObject = null,
}) {
  if (!width || !height || !Array.isArray(objects) || objects.length === 0) {
    return null;
  }

  const sw = Math.max(2, Math.round(Math.max(width, height) * 0.0045));
  const fontSize = Math.max(12, Math.round(Math.max(width, height) * 0.026));
  const padX = Math.max(4, Math.round(fontSize * 0.4));
  const boxH = Math.round(fontSize * 1.45);

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      style={{
        position: 'absolute',
        inset: 0,
        width: '100%',
        height: '100%',
      }}
    >
      {objects.map((obj) => {
        if (!Array.isArray(obj.bbox) || obj.bbox.length !== 4) return null;
        const [x1, y1, x2, y2] = obj.bbox;
        const bw = Math.max(2, x2 - x1);
        const bh = Math.max(2, y2 - y1);
        const color =
          obj.final_decision === 'ACCEPT'
            ? '#16A34A'
            : obj.final_decision === 'REJECT-UNKNOWN' || obj.final_decision === 'REJECT-UNCERTAIN'
              ? '#DC2626'
              : '#D97706';
        const isSel = selectedObjectNumber === obj.object_number;
        const shortLbl = `#${obj.object_number} ${obj.predicted_class || obj.final_decision}`;
        const labelW = Math.min(
          width - 4,
          Math.max(64, Math.round(shortLbl.length * fontSize * 0.58 + padX * 2))
        );
        const lx = Math.max(0, Math.min(x1, width - labelW));
        const ly = y1 >= boxH + 2 ? y1 - boxH : Math.min(height - boxH, y1);
        return (
          <g
            key={obj.object_number}
            style={{ cursor: onSelectObject ? 'pointer' : 'default' }}
            onClick={() => onSelectObject?.(obj.object_number)}
          >
            <rect
              x={x1}
              y={y1}
              width={bw}
              height={bh}
              fill="rgba(15, 23, 42, 0.04)"
              stroke={color}
              strokeWidth={isSel ? sw * 1.7 : sw}
            />
            <rect
              x={lx}
              y={ly}
              width={labelW}
              height={boxH}
              fill={color}
              rx={Math.max(2, Math.round(fontSize * 0.2))}
            />
            <text
              x={lx + padX}
              y={ly + boxH * 0.74}
              fill="#FFFFFF"
              fontSize={fontSize}
              fontWeight="700"
              fontFamily="Inter, system-ui, sans-serif"
            >
              {shortLbl}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
