# Ashkin, Dziedzic, Bjorkholm and Chu, 1986: optical tweezers

Labels: [P] Ashkin's own later accounts, read; [Ab] abstract of the 1986 letter only; [C] calculated here; [A] assumed; [S] secondary.

## 1. Question
Can one focused laser beam hold a small particle in three dimensions, even against the push of its own light?

## 2. Apparatus
- One laser beam, strongly focused by a high numerical aperture microscope objective into water holding dielectric particles [Ab, P].
- Particle sizes: 10 um down to about 25 nm [Ab]. Smallest: colloidal silica of about 250 angstrom [P].
- Wavelength, aperture and powers of the 1986 letter: N/A, not confirmed in an opened source. For the instrument use 1064 nm or 514.5 nm, NA 1.25, waist 0.25 um, water at 295 K, and mark these [A].

## 3. Procedure and reading
- Bring the focus near a bead, watch it jump in, move the stage, and find the speed at which the bead is lost. Reading: um/s, turned into pN with Stokes drag.
- Or record the position of the held bead and take the spread, in nm.
- For tiny particles: lower the power until the particle escapes by Brownian motion. Reading: mW.

## 4. Published result
- Stable single-beam trapping in water from 10 um to about 25 nm: from ray optics into the Rayleigh regime [Ab]. The abstract describes the pull towards the focus as negative light pressure [Ab].
- Uncertainty on the size limit: N/A.
- Later uses named by Ashkin: 8 nm steps of kinesin and 3.4 angstrom steps of RNA polymerase [P]. Nobel Prize 2018.

## 5. Equations
- Small particle (radius a much less than the wavelength), m = n_p/n_m:
  - depth U = (2 pi n_m a^3/c) ((m^2 - 1)/(m^2 + 2)) I0;
  - gradient force = -grad U, proportional to a^3; scattering force proportional to a^6 I/wavelength^4.
- Any size: F = Q n_m P/c. Q depends on size, index and aperture; order 0.1 [A].
- Peak intensity I0 = 2P/(pi w0^2).
- Drag: 6 pi eta a v. Held bead: k <x^2> = k_B T. Corner frequency f_c = k/(2 pi 6 pi eta a).
- Trap condition used for small particles: U at least about 10 k_B T [A for this file; a standard rule].

## 6. What goes wrong
- Brownian motion: below some power a small particle walks out.
- Scattering force pushes the bead downstream, so it rests slightly past the focus [P]. Too little aperture: no trap.
- Drag rises near the glass; heating and light damage; several beads falling into one trap.
- Spherical aberration deep in water weakens the trap.

## 7. Visitor steps
1. Set aperture and power; bring the focus to a bead. At low aperture it is pushed away, at high aperture held.
2. Drag the stage faster until the bead is lost; read the speed; compute the force.
3. Record the jitter, get k from equipartition, compare with step 2.
4. Change the diameter from 1 um to 25 nm and find the smallest power that holds: it climbs as 1/a^3.

## 8. Checks [C]
- Q = 0.1, n = 1.33, P = 1 mW: 0.444 pN.
- Stokes coefficient, 1 um diameter, eta = 1.0e-3 Pa s: 9.42e-9 N s/m; at 10 um/s the drag is 0.094 pN.
- Power for U = 10 k_B T at 295 K, w0 = 0.25 um: 1.15 W for 25 nm silica (n = 1.46); 6.9 mW for 110 nm polystyrene (n = 1.59).

## 9. Myths and mistakes
- The light does not grip by heat or suction. Bending light changes its momentum, and the particle takes the recoil.
- The first optical trap was not this: earlier traps by Ashkin used two beams or gravity.
- The rest point is not exactly the focus.
- Atom trapping and bead trapping were linked: the bead test was tried during a difficult time in the atom work [P].
- A particle of lower index than water is pushed out, not held.

## 10. Sources
- A. Ashkin, J. M. Dziedzic, J. E. Bjorkholm, S. Chu, Opt. Lett. 11, 288-290 (1986), doi:10.1364/OL.11.000288. Abstract text only.
- A. Ashkin, Proc. Natl. Acad. Sci. USA 94, 4853 (1997). Opened: https://pmc.ncbi.nlm.nih.gov/articles/PMC24595/ . Silica size, history.
- A. Ashkin, Nobel lecture, 2018. Opened: https://www.nobelprize.org/uploads/2018/10/ashkin-lecture.pdf . Rest point, motor steps.
- Trap strength against particle index, Bartlett group, University of Bristol. Opened: https://www.chm.bris.ac.uk/pt/bartlett/pdf/2382-final.pdf . Background only.
- Equations of section 5 are the standard dipole and drag forms; not checked against the 1986 letter.
