import { STORY as RING } from './ringstory.js';
// On-screen copy. The ring light steps are the ones of the ring light page. info = text behind the "i" icon.
const MODEL = 'Coarse linear-elastic solve of the real cover shape against a rigid slot, good for direction and order of magnitude. Curve at friction 0.3; the band spans 0.2 to 0.45, an assumed range.';
const LIGHT = 'The light is a stand-in: outer diameter 89 mm, bore 60 mm and height 28 mm follow the owner\'s measurements. Its front is drawn level with the adapter.';
const [, lighton, screws, snapon, grip, lit, snapoff] = RING;
export const STORY = [
  { id: 'parts', rail: 'Parts', name: 'A ring light and a lens cover for a 10x objective', line: 'One printed adapter holds both. Scroll.', span: 0.9, info: RING[0].info },
  { id: 'lighton', ...lighton }, { id: 'screws', ...screws }, { id: 'snapon', ...snapon }, { id: 'grip', ...grip, rail: 'Grip' }, { id: 'lit', ...lit },
  { id: 'overview', rail: 'Cover it', name: 'Now cover the lens, with the light still on', line: 'The cover slides in under the nose and clicks up into the light\'s adapter.', span: 1, info: [LIGHT, 'Objective: Mitutoyo M Plan Apo 10x, chamfered nose, 34 mm working distance.'] },
  { id: 'slots', rail: 'Slots', name: 'The adapter has three slots', line: 'They sit between the set screws.', span: 1.1,
    info: ['Blind slots, 7 mm deep plus a 45 degree roof, cut into the rigid sleeve.', 'A solve of a finger right next to a slot gives the same load on the grip ring as without slots, about 24 N.'] },
  { id: 'cover', rail: 'Cover', name: 'The cover slides in sideways and latches', line: 'A mix of two earlier covers: sideways entry from the click-on one, spring legs from the slide-on one.', span: 1.3,
    info: ['The three legs are 120 degrees apart, so the cover fits in any of three directions.', 'The cradle has 0.5 mm of room around the barrel.', 'Two stiffnesses share this shape, 2x and 4x the latch force of a first print that held too weakly. The 2x is shown here.'] },
  { id: 'slidein', rail: 'Slide in', name: 'Slide it in under the nose', line: 'The barrel passes between two legs and stops in the cradle. The stage can stay where it is.', span: 1.7,
    info: ['The covers need 11.5 to 12 mm below the nose; the working distance is 34 mm.', 'If the light hangs lower than the adapter, hold the cover lower by the same amount. There is about 22 mm to spare.'] },
  { id: 'pushup', rail: 'Push up', name: 'Push up 7.5 mm until it clicks', line: 'Two stiffnesses, same latch: the legs bend inward, then spring out into a groove.', span: 2.1, info: ['2x and 4x compare with the first cover: 9.1 N and 17.7 N of side load on the slots, against 4.5 N.', MODEL] },
  { id: 'latch', rail: 'Latch', name: 'It hangs on the adapter, not on the objective', line: 'Thicker legs and floor, and a rounded corner between them. The floor stays 2 mm below the nose.', span: 1.9,
    info: ['The legs are printed leaning outward by 0.12 mm (2x) or 0.15 mm (4x), so they are still bent about 0.3 mm at rest. That pulls the cover up against the adapter and takes up print tolerance.', 'Pulled straight down without squeezing, the solve gives about 17 N (14 to 24) for the 2x and 33 N (27 to 47) for the 4x. The adapter holds the objective with about 33 N, so squeeze the 4x to take it off.', 'The first print held much less than its solve said, so expect lower forces in practice.'] },
  { id: 'release', rail: 'Release', name: 'Squeeze the legs and it drops out', line: 'About 10 N on each leg for the 2x, 18.5 N for the 4x. The light and its screws are not touched.', span: 1.9, info: ['Thumb and two fingers, one on each ribbed leg.', MODEL] },
  { id: 'snapoff', ...snapoff },
  { id: 'print', rail: 'Print', name: 'Print them as they stand, no supports', line: '<a href="../cad/ringlight_adapter_slots.stl" download>Adapter STL</a>, 41 g &nbsp; <a href="../cad/cover_drop_in_x2.stl" download>2x cover</a>, 9 g &nbsp; <a href="../cad/cover_drop_in_x4.stl" download>4x cover</a>, 11 g', span: 1.2,
    info: ['The adapter replaces the first ring light adapter; the older print has no slots.', 'STEP files sit next to the STL files in the cad folder. Weights are for solid plastic. Sized for a 0.4 mm nozzle and PLA.', 'Print the covers at 100 % infill, as the solve assumes solid plastic. Dots under the floor tell them apart: two for 2x, four for 4x.', 'The leg tips are tapered and the slots 0.5 mm wider on each side, so the cover need not be exactly centered. The 0.25 mm gap at the slot wall and the 0.45 mm latch are starting values.'] },
];
