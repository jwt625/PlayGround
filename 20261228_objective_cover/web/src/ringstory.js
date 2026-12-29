// On-screen copy. info = text behind the "i" icon.
const a = (u, t) => `<a href="${u}" target="_blank" rel="noopener">${t}</a>`;
const MODEL = 'Coarse linear-elastic solve of one finger against a rigid objective, good for direction and order of magnitude. Curve at friction 0.3; the band spans 0.2 to 0.45, an assumed range.';
const LIGHT = `The light is a stand-in. Outer diameter 89 mm, bore 60 mm and height 28 mm follow the owner's measurements (3.5 in, 6 cm, 1 in to 3 cm). No drawing is published. Screw layout follows photos of the ${a('https://www.chutongelec.com/product/4-zone-control-led-ring-light-illuminator/', 'YK-B144T')} and a ${a('http://www.microscopy-uk.org.uk/mag/artjul12/dw-led.html', 'review by David Walker')}; screw size, about 3 mm, is scaled off those photos.`;
export const STORY = [
  { rail: 'Parts', name: 'A ring light that snaps onto a 10x objective', line: 'One printed adapter between an AmScope LED ring and a Mitutoyo M Plan Apo. Scroll.', span: 0.9,
    info: [LIGHT, `Objective from ${a('https://www.edmundoptics.com/p/10x-mitutoyo-plan-apo-infinity-corrected-long-wd-objective/6623/', 'Edmund Optics drawing 46144')}.`] },
  { rail: 'Light on', name: 'The light slips over the adapter', line: 'Both are 28 mm tall, with 1.5 mm of room all round.', span: 1.1, info: [LIGHT] },
  { rail: 'Set screws', name: 'Three screws drop into countersinks', line: 'The cone guides each tip into a blind hole, so the light cannot slide or turn.', span: 1.9,
    info: ['Countersink 8 mm, 90 degrees, into a 3.6 mm hole. An M3 tip drops into the hole; a 4 mm tip stops on the cone.', 'The screws press on the rigid sleeve only. They never load the fingers or the objective.'] },
  { rail: 'Snap on', name: 'Then light and adapter go on together', line: 'Six fingers open over the grip ring and close behind it.', span: 2.1, info: [MODEL, 'Pushing on takes about 23 N (18 to 33 N over the friction range).'] },
  { rail: 'Section', name: 'It holds the grip ring by both edges', line: 'The lip pulls the front cone tight against the ring.', span: 1.3,
    info: ['The lip is still bent 0.2 mm at rest, which takes up print tolerance.', 'Sized for the chamfered-nose objective. The older rubber-ring version has a grip ring about 0.5 mm longer, so the lip would catch much less.'] },
  { rail: 'Lit', name: 'The light sits behind the nose', line: 'The nose stands 13 mm proud, clear of the beam from the LEDs to the field center.', span: 1.2,
    info: ['Straight lines from the LED rows to the center of the field pass about 8 mm outside the nose.', LIGHT] },
  { rail: 'Snap off', name: 'Pull, and both come off with the screws still set', line: 'It clears the nose in 41 mm, so the stage can stay where it is.', span: 2,
    info: ['Pulling off takes about 33 N (26 to 46 N over the friction range). Light and adapter weigh about 2.9 N, taking 250 g for the light from retail listings.', 'With the light level with the adapter, the pair needs 28 mm below the nose. The working distance is 34 mm.', MODEL] },
  { rail: 'Print', name: 'Print it as it stands, no supports', line: '<a href="../cad/ringlight_adapter.stl" download>Adapter STL</a>, 42 g solid', span: 1.1,
    info: ['A STEP file sits next to the STL in the cad folder.', 'Sized for a 0.4 mm nozzle and PLA. Not printed yet: 0.30 mm of radial clearance to the ring and 0.25 mm to the barrel, as on the covers.'] },
];
