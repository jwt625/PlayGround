// Target pictures of words for solver tests, k samples per wall unit.
export function words(list, w, h, k = 2) {
  const c = document.createElement('canvas');
  c.width = w * k; c.height = h * k;
  const g = c.getContext('2d', { willReadFrequently: true });
  return list.map((s) => {
    g.fillStyle = '#000'; g.fillRect(0, 0, c.width, c.height);
    let size = c.height * 0.9;
    g.font = `600 ${size}px Helvetica, Arial, sans-serif`;
    size *= Math.min(1, (c.width * 0.94) / g.measureText(s).width);
    g.font = `600 ${size}px Helvetica, Arial, sans-serif`;
    g.fillStyle = '#fff'; g.textAlign = 'center'; g.textBaseline = 'middle';
    g.fillText(s, c.width / 2, c.height * 0.53);
    const d = g.getImageData(0, 0, c.width, c.height).data;
    return Float32Array.from({ length: c.width * c.height }, (_, i) => d[4 * i] / 255);
  });
}
