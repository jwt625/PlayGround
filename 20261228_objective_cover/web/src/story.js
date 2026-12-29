// On-screen copy. info = text behind the "i" icon.
const a = (u, t) => `<a href="${u}" target="_blank" rel="noopener">${t}</a>`;
const DRAW = `${a('https://www.edmundoptics.com/p/10x-mitutoyo-plan-apo-infinity-corrected-long-wd-objective/6623/', 'Edmund Optics drawing 46144')}, Thorlabs drawing MY10X-803 (${a('https://www.closeuphotography.com/mitutoyo-10x-m-plan-apo', 'copy')}) and ${a('https://www.usinenouvelle.com/expo/medias/5/8/6/012306685.pdf', 'Mitutoyo catalog, p.446')}`;
const MODEL = 'Coarse linear-elastic solve of the real part shape against a rigid objective, good for direction and order of magnitude. Curve at friction 0.3; the band spans 0.2 to 0.45, an assumed range.';
const PLA = `PLA: 2.2 to 2.7 GPa, breaks at 7.5 % strain across layers and 12 % along them (Bambu PLA Basic data sheet, ${a('https://www.additive-x.com/shop/mpattachments/file/viewonline/id/494/product_id/2236', 'copy')}).`;

export const STORY = [
  { rail: 'Objective', name: 'A lens cover that goes on while the objective stays mounted', line: 'Mitutoyo M Plan Apo 10x. Scroll.', span: 0.8,
    info: [`Model built from ${DRAW}.`, 'Lens recess, bore and engraving layout are read off photos.'] },
  { rail: 'Grip ring', name: 'All it can hold on to is a 0.9 mm edge', line: 'The grip ring stands 0.9 mm proud of the barrel.', span: 1,
    info: [`Diameters and length: ${DRAW}.`, 'Ring position, 23 to 38 mm from the mounting shoulder, is scaled off the Edmund and Thorlabs drawings, which agree within 0.1 mm.'] },
  { rail: 'Click on', name: 'Version one clicks on from the side', line: 'Two arms spread over the grip ring and close around it.', span: 1.7,
    info: ['The arms wrap 120 degrees to each side, so the opening is narrower than the ring.', MODEL, PLA] },
  { rail: 'Slide up', name: 'Then slides up 6.5 mm and locks', line: 'The rim closes around the nose as the lips drop off the back edge of the ring.', span: 1.7,
    info: ['The lips press on the ring while it slides, so the cover stays where you leave it.', 'Pulling it off takes about 10 N. The cover weighs about 10 g, 0.1 N.', MODEL] },
  { rail: 'Slide on', name: 'Version two goes straight on', line: 'It needs 44 mm of free space below the nose, 10 mm more than the working distance gives.', span: 2.1,
    info: ['Lower the stage by at least 10 mm, or turn the objective out of the way first. The side version fits within the 34 mm working distance.', MODEL, PLA] },
  { rail: 'Section', name: 'Six fingers hook behind the ring', line: 'The 45 degree lip keeps pulling the cover against the nose.', span: 1.2,
    info: ['Pushing it on takes about 4 N averaged over 0.7 mm of travel, as plotted, with single steps up to 8 N. Sliding along the ring takes under 2 N.', 'The lip is still bent 0.2 mm at rest. That takes up print tolerance, so the cover does not rattle.', 'Pulling it off takes about 6 N.'] },
  { rail: 'Both noses', name: 'Fits the chamfered and the rubber-ring nose', line: 'The cover touches metal only, never the lens.', span: 1.2,
    info: [`Left: chamfered nose, ${a('https://www.closeuphotography.com/mitutoyo-10x-m-plan-apo', 'sold as 378-803-3')}, seated on its chamfer. Right: the older rubber-ring nose, seated on its flat shoulder.`, `Mitutoyo listed the rubber-ring shape as ${a('https://wikis.mit.edu/confluence/download/attachments/70813348/Microscope%20Units%2C%20Objectives%2C%20Eyepieces%20and%20Accessories.pdf?api=v2', '378-803-2')}; its later French catalog still draws that shape under 378-803-3. Go by the nose, not the number.`, 'Ring position of the older model is scaled off catalog line art, about 0.3 mm uncertain. Only the cover is cut in this view.'] },
  { rail: 'Print', name: 'Print them as they stand, no supports', line: '<a href="../cad/cover_side_click.stl" download>Side-click STL</a>, 9.7 g &nbsp; <a href="../cad/cover_slide_on.stl" download>Slide-on STL</a>, 10.4 g', span: 1,
    info: ['STEP files sit next to the STL files in the cad folder.', 'Sized for a 0.4 mm nozzle and PLA. Every overhang is 45 degrees or steeper. Weights are for solid plastic.', 'First print 2026-12-28, fit not checked yet: 0.25 mm of radial clearance to the barrel and 0.30 mm to the ring are starting values.'] },
];
