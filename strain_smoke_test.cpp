/*
 Local build-verification test for Strain, which had zero existing test
 coverage in this fork despite being touched by the degenerate-fit guard
 added alongside issue #16 (crack/discontinuity diagnostic).

 1. Known-answer case: a globally linear (affine) displacement field is
    assigned to every POI directly (u = ux*x + uy*y, v = vx*x + vy*y for
    chosen constants). A local [1,dx,dy] least-squares fit of a globally
    linear field is exact everywhere (no approximation error), so
    Strain::compute() should recover the exact ux/uy/vx/vy at every POI --
    a much stronger check than a loose numerical tolerance.
 2. Degenerate-fit guard: a query POI whose neighbors are all placed exactly
    collinear (same y, varying x) makes the [1,dx,dy] design matrix's dy
    column identically zero -- rank-deficient, less than 3. Confirms the
    guard added to Strain::compute() actually fires (leaves strain at its
    untouched default) instead of solving into an arbitrary result.
 3. Reach: every fit reports the distance to the farthest POI it used. On a
    10 px lattice a 30 px radius uses nothing at 30 px exactly, so an interior
    fit reaches sqrt(20^2 + 20^2); a POI the ZNCC threshold excludes does not
    count; and a radius too small for the minimum reaches outside itself. For
    POI2D, POI2DS and POI3D alike. NEGATIVE CHECK (2026-12-23): with the
    subregion radius reported instead, all six of the fitted cases fail.
*/

#include <functional>
#include <iostream>
#include <limits>
#include <random>

#include "opencorr.h"

using namespace opencorr;
using namespace std;

//--- strain on a surface in space (POI2DS) ---
//
//The fit used to run against x, y and z together. On a surface z follows from x and y, so
//the three cannot be told apart and the answer was the noise in z, amplified: on a plate at
//20 degrees with a strain of 0.0100, 0.0069 +- 0.0234. Exactly flat it was rank deficient and
//no strain came back at all. Every case is therefore away from square to the camera, and has
//an answer known on paper.
//
//NEGATIVE CHECKS (2026-12-23), each turning a case below red: the old fit; the plane fitted
//along z instead of square to itself; w' left out of the Green strain; the normal turned to
//face the camera; the unmeasured components left at zero; a neighbor without coordinates
//let into the fit.
typedef Eigen::Vector3f Vec;

vector<POI2DS> surface(const std::function<Vec(float, float)>& shape, const std::function<Vec(Vec)>& moved,
	float noise = 0.f)
{
	std::mt19937 generator(7);
	std::normal_distribution<float> error(0.f, 1.f);
	vector<POI2DS> queue;
	for (int r = 0; r < 31; r++)
	{
		for (int c = 0; c < 31; c++)
		{
			POI2DS poi(Point2D(c * 5.f, r * 5.f));
			const Vec at = shape((c - 15) * 0.25f, (r - 15) * 0.25f);
			const Vec to = moved(at);
			//triangulation is some three times worse in depth
			const Vec e1(noise * error(generator), noise * error(generator), 3.f * noise * error(generator));
			const Vec e2(noise * error(generator), noise * error(generator), 3.f * noise * error(generator));
			const Vec ref = at + e1, tar = to + e2;
			poi.ref_coor = Point3D(ref.x(), ref.y(), ref.z());
			poi.tar_coor = Point3D(tar.x(), tar.y(), tar.z());
			poi.deformation.u = tar.x() - ref.x();
			poi.deformation.v = tar.y() - ref.y();
			poi.deformation.w = tar.z() - ref.z();
			poi.result.r1r2_zncc = poi.result.r1t1_zncc = poi.result.r1t2_zncc = 1.f;
			queue.push_back(poi);
		}
	}
	return queue;
}

//the largest departure from the expected in-plane strain, over points with a whole neighborhood
float worstStrain(vector<POI2DS> queue, float exx, float eyy, float exy, int approximation = 2)
{
	Strain strain(25.f, 5, 4);
	strain.setApproximation(approximation);
	strain.prepare(queue);
	strain.compute(queue);
	float worst = 0.f;
	for (int r = 5; r < 26; r++)
	{
		for (int c = 5; c < 26; c++)
		{
			const POI2DS& poi = queue[r * 31 + c];
			const float off = max(fabs(poi.strain.exx - exx), max(fabs(poi.strain.eyy - eyy), fabs(poi.strain.exy - exy)));
			//a NaN or a fit that was never made is not a small error
			worst = (poi.strain_reach > 0.f && off == off) ? max(worst, off) : 1e9f;
			if (worst > 1e8f) return worst;
		}
	}
	return worst;
}

int surfaceStrainFailures()
{
	int failures = 0;
	auto expect = [&failures](const char* what, bool ok, float value)
	{
		cout << "  " << (ok ? "PASS" : "FAIL") << ": " << what << " (" << value << ")" << endl;
		if (!ok) failures++;
	};
	cout << endl << "=== Strain on a surface in space ===" << endl;

	const float pi = 3.14159265f;
	for (float degrees : { 0.f, 20.f, -40.f, 60.f })
	{
		//turned about y and stretched along its own length, which is where x-hat points
		const Vec along(cos(degrees * pi / 180.f), 0.f, sin(degrees * pi / 180.f)), y(0.f, 1.f, 0.f);
		auto plate = [&](float s, float t) { return Vec(Vec(0.f, 0.f, 500.f) + s * along + t * y); };
		auto stretch = [&](Vec p) { return Vec(p + 0.01f * along * along.dot(p - Vec(0.f, 0.f, 500.f))); };
		cout << "  plate turned by " << degrees << " degrees" << endl;
		expect("its stretch is recovered", worstStrain(surface(plate, stretch), 0.01f + 0.00005f, 0.f, 0.f) < 5e-5f,
			worstStrain(surface(plate, stretch), 0.01f + 0.00005f, 0.f, 0.f));
		const float noisy = worstStrain(surface(plate, stretch, 0.001f), 0.01f + 0.00005f, 0.f, 0.f);
		expect("and survives noise in depth", noisy < 0.004f, noisy);
	}

	//a plate facing the camera has the strain 2D DIC would give it, the sign of shear included
	auto facing = [](float s, float t) { return Vec(s, t, 500.f); };
	auto sheared = [](Vec p) { return Vec(p.x() + 0.002f * p.x() + 0.012f * p.y(), p.y() + 0.004f * p.x() - 0.003f * p.y(), p.z()); };
	const float shear = worstStrain(surface(facing, sheared), 0.002f, -0.003f, 0.008f, 1);
	expect("facing the camera, x, y and shear are those of 2D DIC", shear < 5e-5f, shear);

	//a cylinder about y, from square to the camera at its middle to 54 degrees at its sides
	auto cylinder = [](float s, float t) { return Vec(4.f * sin(s / 4.f), t, 500.f - 4.f * cos(s / 4.f)); };
	const Eigen::Matrix3f turn = (Eigen::AngleAxisf(0.3f, Vec(1.f, 2.f, -1.f).normalized())).toRotationMatrix();
	const float rigid = worstStrain(surface(cylinder, [&](Vec p) { return Vec(turn * (p - Vec(0.f, 0.f, 500.f)) + Vec(3.f, -2.f, 510.f)); }), 0.f, 0.f, 0.f);
	expect("a curved body turned by 17 degrees has no strain", rigid < 1e-3f, rigid);
	const float grown = worstStrain(surface(cylinder, [](Vec p) { return Vec(p + 0.02f * (p - Vec(0.f, 0.f, 500.f))); }), 0.0202f, 0.0202f, 0.f);
	expect("a curved body grown by 2 per cent strains so in every direction", grown < 1e-3f, grown);

	//Curved AND steep, 34 to 80 degrees from the camera. The touching plane has to be the one
	//square to the surface: fitted along z it leans, the body keeps a slope in its own plane,
	//and turning it shows up as strain.
	auto steep = [](float s, float t) { return Vec(4.f * sin(1.f + s / 9.f), t, 500.f - 4.f * cos(1.f + s / 9.f)); };
	const float steep_rigid = worstStrain(surface(steep, [&](Vec p) { return Vec(turn * (p - Vec(0.f, 0.f, 500.f)) + Vec(0.f, 0.f, 500.f)); }), 0.f, 0.f, 0.f);
	expect("nor has one seen steeply", steep_rigid < 2e-5f, steep_rigid);

	//across the surface nothing was measured, and that is not a strain of zero
	vector<POI2DS> queue = surface(facing, sheared);
	queue[15 * 31 + 17].deformation.u = std::numeric_limits<float>::quiet_NaN();
	queue[15 * 31 + 14].ref_coor.z = std::numeric_limits<float>::quiet_NaN();
	Strain strain(25.f, 5, 4);
	strain.setApproximation(1);
	strain.prepare(queue);
	strain.compute(queue);
	const StrainVector3D& middle = queue[15 * 31 + 15].strain;
	expect("across the surface there is no number", std::isnan(middle.ezz) && std::isnan(middle.eyz) && std::isnan(middle.ezx), middle.ezz);
	expect("a neighbor that was not located stays out of the fit", fabs(middle.exx - 0.002f) < 5e-5f, middle.exx);
	expect("and gets no strain of its own", queue[15 * 31 + 14].strain_reach == 0.f && queue[15 * 31 + 17].strain_reach == 0.f, queue[15 * 31 + 14].strain_reach);

	//a match that failed is nowhere, not at the origin
	Calibration camera1, camera2;
	Stereovision stereo(&camera1, &camera2, 1);
	Point2D lost(std::numeric_limits<float>::quiet_NaN(), 10.f), found(10.f, 10.f);
	const Point3D nowhere = stereo.reconstruct(lost, found);
	expect("a failed match has no place in space", std::isnan(nowhere.x) && std::isnan(nowhere.y) && std::isnan(nowhere.z), nowhere.x);
	return failures;
}

int main()
{
	int failures = 0;
	omp_set_num_threads(4);

	//--- known-answer case: globally linear displacement field ---
	cout << "=== Known-answer case: globally linear (affine) displacement field ===" << endl;
	float true_ux = 0.02f, true_uy = -0.01f, true_vx = 0.005f, true_vy = 0.03f;

	vector<POI2D> poi_queue;
	for (int y = 0; y <= 100; y += 10)
	{
		for (int x = 0; x <= 100; x += 10)
		{
			POI2D poi(Point2D((float)x, (float)y));
			poi.deformation.u = true_ux * x + true_uy * y;
			poi.deformation.v = true_vx * x + true_vy * y;
			poi.result.zncc = 1.f;
			poi_queue.push_back(poi);
		}
	}

	Strain strain(25.f, 4, 4);
	strain.setApproximation(1); //Cauchy strain: exx=ux, eyy=vy, exy=0.5*(uy+vx), exact for this affine field
	strain.prepare(poi_queue);
	strain.compute(poi_queue);

	float max_err_exx = 0.f, max_err_eyy = 0.f, max_err_exy = 0.f;
	int interior_checked = 0;
	for (auto& poi : poi_queue)
	{
		//skip the queue's own border POIs -- their neighbor count within the search radius
		//is legitimately smaller and less numerically exact near the edge of the sampled grid
		if (poi.x < 20.f || poi.x > 80.f || poi.y < 20.f || poi.y > 80.f) continue;

		float expected_exx = true_ux, expected_eyy = true_vy, expected_exy = 0.5f * (true_uy + true_vx);
		max_err_exx = max(max_err_exx, fabs(poi.strain.exx - expected_exx));
		max_err_eyy = max(max_err_eyy, fabs(poi.strain.eyy - expected_eyy));
		max_err_exy = max(max_err_exy, fabs(poi.strain.exy - expected_exy));
		interior_checked++;
	}
	cout << "  checked " << interior_checked << " interior POIs, max abs error: exx=" << max_err_exx
		<< " eyy=" << max_err_eyy << " exy=" << max_err_exy << endl;
	bool affine_ok = interior_checked > 0 && max_err_exx < 1e-4f && max_err_eyy < 1e-4f && max_err_exy < 1e-4f;
	cout << "  " << (affine_ok ? "PASS" : "FAIL") << ": exact recovery of a globally linear field's strain" << endl;
	if (!affine_ok) failures++;

	//--- degenerate-fit guard ---
	cout << endl << "=== Degenerate-fit guard: exactly collinear neighbors ===" << endl;
	vector<POI2D> degenerate_queue;
	POI2D query_poi(Point2D(50.f, 50.f));
	query_poi.result.zncc = 1.f;
	degenerate_queue.push_back(query_poi);
	//every neighbor at the same y as the query POI: the dy column of the design matrix is
	//identically zero, so the fit can never distinguish uy/vy -- rank 2, not 3
	for (int dx = -20; dx <= 20; dx += 5)
	{
		if (dx == 0) continue;
		POI2D neighbor(Point2D(50.f + dx, 50.f));
		neighbor.deformation.u = 0.01f * dx;
		neighbor.deformation.v = 0.01f * dx;
		neighbor.result.zncc = 1.f;
		degenerate_queue.push_back(neighbor);
	}

	Strain degenerate_strain(25.f, 4, 4);
	degenerate_strain.prepare(degenerate_queue);
	degenerate_strain.compute(degenerate_queue);

	bool guard_ok = degenerate_queue[0].strain.exx == 0.f
		&& degenerate_queue[0].strain.eyy == 0.f
		&& degenerate_queue[0].strain.exy == 0.f;
	cout << "  query POI strain after degenerate fit: exx=" << degenerate_queue[0].strain.exx
		<< " eyy=" << degenerate_queue[0].strain.eyy << " exy=" << degenerate_queue[0].strain.exy << endl;
	cout << "  " << (guard_ok ? "PASS" : "FAIL") << ": degenerate (rank-deficient) local fit left strain untouched, not solved into a value" << endl;
	if (!guard_ok) failures++;

	//--- reach of the fit ---
	cout << endl << "=== Reach: the farthest POI each fit used ===" << endl;
	auto check = [&failures](const char* what, float got, float expected)
	{
		bool ok = fabs(got - expected) < 1e-3f;
		cout << "  " << (ok ? "PASS" : "FAIL") << ": " << what << ", reach " << got
			<< ", expected " << expected << endl;
		if (!ok) failures++;
	};
	check("a degenerate fit leaves the reach untouched", degenerate_queue[0].strain_reach, 0.f);

	const int side = 11, center = 5 * side + 5; //the POI at (50, 50)
	auto reachAt = [&](float radius, int minimum, bool drop_corner_ring)
	{
		vector<POI2D> queue = poi_queue;
		for (auto& poi : queue)
		{
			poi.strain_reach = 0.f;
			if (drop_corner_ring && fabs(poi.x - 50.f) == 20.f && fabs(poi.y - 50.f) == 20.f)
				poi.result.zncc = 0.5f;
		}
		Strain reach_strain(radius, minimum, 4);
		reach_strain.prepare(queue);
		reach_strain.compute(queue);
		return queue[center].strain_reach;
	};
	check("2D, a POI exactly on the radius is not used", reachAt(30.f, 4, false), sqrt(800.f));
	check("2D, just past it, it is", reachAt(30.01f, 4, false), 30.f);
	check("2D, a POI below the ZNCC threshold does not count", reachAt(30.f, 4, true), sqrt(500.f));
	check("2D, a radius too small for the minimum reaches outside it", reachAt(6.f, 9, false), sqrt(200.f));

	//ref_coor is given out of plane, or the fit is rank deficient in z; and at ten times
	//the scale, so a reach taken in the wrong coordinates cannot pass
	vector<POI2DS> stereo_queue;
	for (auto& flat : poi_queue)
	{
		POI2DS poi(Point2D(flat.x, flat.y));
		poi.ref_coor = Point3D(flat.x * 10.f, flat.y * 10.f, (flat.x - 50.f) * (flat.y - 50.f) * 0.1f);
		poi.result.r1r2_zncc = poi.result.r1t1_zncc = poi.result.r1t2_zncc = 1.f;
		stereo_queue.push_back(poi);
	}
	Strain stereo_strain(30.f, 5, 4);
	stereo_strain.prepare(stereo_queue);
	stereo_strain.compute(stereo_queue);
	check("stereo, in reference-view pixels", stereo_queue[center].strain_reach, sqrt(800.f));

	vector<POI3D> volume_queue;
	for (int z = 0; z <= 60; z += 10)
		for (int y = 0; y <= 60; y += 10)
			for (int x = 0; x <= 60; x += 10)
			{
				POI3D poi(Point3D((float)x, (float)y, (float)z));
				poi.result.zncc = 1.f;
				volume_queue.push_back(poi);
			}
	Strain volume_strain(20.f, 5, 4);
	volume_strain.prepare(volume_queue);
	volume_strain.compute(volume_queue);
	check("volume, all three axes", volume_queue[3 * 49 + 3 * 7 + 3].strain_reach, sqrt(300.f));

	//A crack at y = 100, one side moved up by 0.8 px and the other down by 0.7, neither
	//strained: laid across it, the plane shows the opening as a strain of several per cent.
	//Red until 2026-12-28, there being no way to say where the crack was.
	{
		Image2D nothing(200, 200);
		OrderedRegion2D cracked;
		cracked.add(make_unique<Polygon2D>(vector<int>{ 0, 199, 199, 0 }, vector<int>{ 0, 0, 199, 199 }));
		cracked.cut(make_unique<Polygon2D>(vector<int>{ -10, 210, 210, -10 }, vector<int>{ 99, 99, 101, 101 }));
		const ValidPixelMask2D sides(cracked, 200, 200, 0);
		vector<POI2D> plane;
		vector<POI2DS> surface;
		for (int y = 22; y <= 178; y += 6)
			for (int x = 22; x <= 178; x += 6)
			{
				if (!sides.isValid(x, y)) continue;
				const float v = y < 100 ? -0.8f : 0.7f;
				plane.push_back(POI2D(Point2D((float)x, (float)y)));
				plane.back().deformation.v = v;
				plane.back().result.zncc = 1.f;
				POI2DS space((float)x, (float)y);
				space.ref_coor = Point3D(0.1f * x, 0.1f * y, 300.f);
				space.deformation.v = 0.1f * v;
				space.result.r1r2_zncc = space.result.r1t1_zncc = space.result.r1t2_zncc = 1.f;
				surface.push_back(space);
			}
		Strain sided(25.f, 5, 4);
		const auto worst = [&](auto& queue, const ValidPixelMask2D* mask) {
			sided.setValidPixels(mask);
			sided.prepare(queue);
			for (auto& poi : queue) poi.strain.eyy = 9.f;
			sided.compute(queue);
			float most = 0.f;
			for (const auto& poi : queue) most = max(most, fabs(poi.strain.eyy));
			return most;
		};
		check("across a crack, photographs (the fixture bites)", worst(plane, nullptr) > 0.02f ? 1.f : 0.f, 1.f);
		check("each side of a crack for itself, photographs", worst(plane, &sides), 0.f);
		check("each side of a crack for itself, a surface", worst(surface, &sides), 0.f);
	}

	failures += surfaceStrainFailures();

	cout << endl << (failures == 0 ? "ALL CHECKS PASSED" : "SOME CHECKS FAILED") << " (" << failures << " failure(s))" << endl;
	return failures == 0 ? 0 : 1;
}
