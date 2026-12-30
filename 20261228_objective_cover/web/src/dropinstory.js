// On-screen copy. info = text behind the "i" icon.
const MODEL = 'Coarse linear-elastic solve of the real cover shape against a rigid slot, good for direction and order of magnitude. Curve at friction 0.3; the band spans 0.2 to 0.45, an assumed range.';
const LIGHT = 'The light is a stand-in: outer diameter 89 mm, bore 60 mm and height 28 mm follow the owner\'s measurements. Its front is drawn level with the adapter.';
export const STORY = [
  { rail: 'Overview', name: 'Cover the lens with the ring light still on', line: 'The cover slides in under the nose and clicks up into the light\'s adapter. Scroll.', span: 1, info: [LIGHT, 'Objective: Mitutoyo M Plan Apo 10x, chamfered nose, 34 mm working distance.'] },
  { rail: 'Slots', name: 'The adapter gets three slots', line: 'They sit between the set screws. The snap on the objective stays the same.', span: 1.1,
    info: ['Blind slots, 7 mm deep plus a 45 degree roof, cut into the rigid sleeve.', 'A solve of a finger right next to a slot gives the same load on the grip ring as before, about 24 N.'] },
  { rail: 'Cover', name: 'The cover is a mix of the first two', line: 'Sideways entry from the click-on version, spring legs from the slide-on version.', span: 1.3,
    info: ['The three legs are 120 degrees apart, so the cover fits in any of three directions.', 'The cradle has 0.5 mm of room around the barrel.'] },
  { rail: 'Slide in', name: 'Slide it in under the nose', line: 'The barrel passes between two legs and stops in the cradle. The stage can stay where it is.', span: 1.7,
    info: ['The cover needs 11 mm below the nose; the working distance is 34 mm.', 'If the light hangs lower than the adapter, hold the cover lower by the same amount. There is about 22 mm to spare.'] },
  { rail: 'Push up', name: 'Push up 7.5 mm until it clicks', line: 'The legs bend inward, then spring out into a groove.', span: 1.9, info: [MODEL] },
  { rail: 'Section', name: 'It hangs on the adapter, not on the objective', line: 'The floor stays 2 mm below the nose.', span: 1.5,
    info: ['The legs are still bent 0.15 mm at rest, which pulls the cover up against the adapter and takes up print tolerance.', 'Pulled straight down without squeezing, it lets go at about 8 N (7 to 12 N over the friction range). The adapter holds the objective with about 33 N, so the light stays on.'] },
  { rail: 'Release', name: 'Squeeze the legs and it drops out', line: 'About 4.5 N on each leg. The light and its screws are not touched.', span: 1.9, info: ['Thumb and two fingers, one on each ribbed leg.', MODEL] },
  { rail: 'Print', name: 'Print both as they stand, no supports', line: '<a href="../cad/ringlight_adapter_slots.stl" download>Adapter STL</a>, 41 g &nbsp; <a href="../cad/cover_drop_in.stl" download>Cover STL</a>, 8 g', span: 1.2,
    info: ['The adapter replaces the first ring light adapter; the older print has no slots.', 'STEP files sit next to the STL files in the cad folder. Weights are for solid plastic. Sized for a 0.4 mm nozzle and PLA.', 'Not printed yet. The leg tips are tapered and the slots 0.5 mm wider on each side, so the cover need not be exactly centered. The 0.25 mm gap at the slot wall and the 0.45 mm latch are starting values.'] },
];
