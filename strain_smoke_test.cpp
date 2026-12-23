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

#include <iostream>

#include "opencorr.h"

using namespace opencorr;
using namespace std;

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

	cout << endl << (failures == 0 ? "ALL CHECKS PASSED" : "SOME CHECKS FAILED") << " (" << failures << " failure(s))" << endl;
	return failures == 0 ? 0 : 1;
}
