/*
 Local build-verification test for Shape2D/Polygon2D/Circle2D/Ellipse2D, issue #9.

 1. Known-geometry spot checks: a square (convex) and an L-shape (concave --
    the harder case for a point-in-polygon test) against hand-verified
    inside/outside/boundary points.
 2. Area cross-check: getOwnedPixels() pixel counts compared against the
    analytic area (shoelace formula for the polygons, pi*r^2 for the
    circle) -- a much stronger check than spot-testing a few points, since
    a systematically-biased contains() would still pass individual spot
    checks but fail an area comparison.
 3. Practical use: build a masked POI queue directly from getOwnedPixels(),
    confirming it's already usable for ROI-restricted POI construction even
    without kernel (per-subset) mask integration.
*/

#include <cmath>
#include <iostream>

#include "opencorr.h"

using namespace opencorr;
using namespace std;

int main()
{
	int failures = 0;

	//--- square (convex), 10x10, corners at (10,10) and (20,20) ---
	cout << "=== Square (convex) ===" << endl;
	vector<int> sq_x = { 10, 20, 20, 10 };
	vector<int> sq_y = { 10, 10, 20, 20 };
	Polygon2D square(sq_x, sq_y);

	bool square_ok = square.contains(15, 15)   //center: inside
		&& square.contains(11, 11)             //just inside corner
		&& !square.contains(5, 15)             //left of the square: outside
		&& !square.contains(25, 15)            //right of the square: outside
		&& !square.contains(15, 5)             //above: outside
		&& !square.contains(15, 25);           //below: outside
	cout << "  " << (square_ok ? "PASS" : "FAIL") << ": spot checks (center in, well outside each direction out)" << endl;
	if (!square_ok) failures++;

	//--- L-shape (concave) ---
	// (0,0)-(10,0)-(10,5)-(5,5)-(5,10)-(0,10), an L covering the top-left 10x10 minus the
	// bottom-right 5x5 quadrant
	cout << endl << "=== L-shape (concave) ===" << endl;
	vector<int> l_x = { 0, 10, 10, 5, 5, 0 };
	vector<int> l_y = { 0, 0, 5, 5, 10, 10 };
	Polygon2D lshape(l_x, l_y);

	bool concave_ok = lshape.contains(2, 2)     //top-left arm: inside
		&& lshape.contains(8, 2)                //top-right arm: inside
		&& lshape.contains(2, 8)                //bottom-left arm: inside
		&& !lshape.contains(8, 8);              //the notched-out bottom-right quadrant: outside
	cout << "  " << (concave_ok ? "PASS" : "FAIL") << ": correctly handles the concave notch (not just a convex hull)" << endl;
	if (!concave_ok) failures++;

	//--- area cross-check ---
	cout << endl << "=== Area cross-check (pixel count vs analytic area) ===" << endl;
	auto shoelaceArea = [](const vector<int>& xs, const vector<int>& ys) -> float
	{
		float area = 0.f;
		int n = (int)xs.size();
		for (int i = 0; i < n; i++)
		{
			int j = (i + 1) % n;
			area += (float)xs[i] * ys[j] - (float)xs[j] * ys[i];
		}
		return fabs(area) / 2.f;
	};

	//Polygon2D now classifies every boundary pixel as inside (a deliberate fix for a prior
	//inconsistency where different edges of the same simple polygon resolved oppositely --
	//see oc_shape.cpp), so the discrete pixel count is the CLOSED-boundary count, not the
	//continuous shoelace area: an NxN axis-aligned square with all four edges included is
	//(N+1)^2 pixels, not N^2 -- the classic fencepost distinction between a continuous area
	//and an inclusive discrete grid. Asserting the exact hand-derived count (rather than a
	//loose tolerance around the continuous area) both confirms the fix and pins the
	//convention down precisely.
	float square_analytic = shoelaceArea(sq_x, sq_y);
	int square_pixels = (int)square.getOwnedPixels().size();
	int square_expected = 11 * 11; //vertices at (10,10)-(20,20): 11 integer values per axis, inclusive
	cout << "  square: analytic area=" << square_analytic << ", pixel count=" << square_pixels
		<< " (expected, boundary-inclusive: " << square_expected << ")" << endl;
	bool square_area_ok = square_pixels == square_expected;
	cout << "  " << (square_area_ok ? "PASS" : "FAIL") << endl;
	if (!square_area_ok) failures++;

	float l_analytic = shoelaceArea(l_x, l_y);
	int l_pixels = (int)lshape.getOwnedPixels().size();
	//hand-derived: bottom band x in [0,10] y in [0,5] inclusive (11*6=66) plus the new rows
	//the left arm adds above it, x in [0,5] y in [6,10] inclusive (6*5=30, y=5 row already
	//counted in the bottom band) = 96
	int l_expected = 11 * 6 + 6 * 5;
	cout << "  L-shape: analytic area=" << l_analytic << ", pixel count=" << l_pixels
		<< " (expected, boundary-inclusive: " << l_expected << ")" << endl;
	bool l_area_ok = l_pixels == l_expected;
	cout << "  " << (l_area_ok ? "PASS" : "FAIL") << endl;
	if (!l_area_ok) failures++;

	//--- circle ---
	cout << endl << "=== Circle ===" << endl;
	Circle2D circle(50, 50, 20.f);
	bool circle_ok = circle.contains(50, 50)      //center
		&& circle.contains(50, 69)                //just inside the top (radius 20, so y=30..70)
		&& !circle.contains(50, 29)                //just outside the top
		&& !circle.contains(80, 80);               //far outside
	cout << "  " << (circle_ok ? "PASS" : "FAIL") << ": spot checks" << endl;
	if (!circle_ok) failures++;

	float circle_analytic = 3.14159265f * 20.f * 20.f;
	int circle_pixels = (int)circle.getOwnedPixels().size();
	cout << "  analytic area=" << circle_analytic << ", pixel count=" << circle_pixels << endl;
	bool circle_area_ok = fabs(circle_pixels - circle_analytic) < 0.05f * circle_analytic;
	cout << "  " << (circle_area_ok ? "PASS" : "FAIL") << endl;
	if (!circle_area_ok) failures++;

	//--- ellipse (axis-aligned) ---
	//Lopsided on purpose: semi-axes 30 and 12 on a half-pixel centre, so an
	//implementation that swapped the axes, or rounded the centre, fails a spot check.
	//Negative-checked 2026-10-10: axes swapped fails the spot checks and the area;
	//the centre rounded fails the spot checks (its area is unchanged, as it would be).
	//Not covered: boundary inclusivity, since no integer pixel lies exactly on this
	//ellipse's boundary.
	cout << endl << "=== Ellipse ===" << endl;
	Ellipse2D ellipse(60.5f, 40.f, 30.f, 12.f);
	bool ellipse_ok = ellipse.contains(60, 40)    //centre
		&& ellipse.contains(90, 40)               //29.5 to the right: inside
		&& !ellipse.contains(91, 40)              //30.5 to the right: outside
		&& ellipse.contains(31, 40)               //29.5 to the left: inside
		&& !ellipse.contains(30, 40)              //30.5 to the left: outside (a rounded centre would let it in)
		&& ellipse.contains(60, 51)               //11 below: inside
		&& !ellipse.contains(60, 52)              //12 below is the semi-axis, but the half-pixel
		                                          //centre puts x=60 a hair off it: just outside
		&& !ellipse.contains(61, 69);             //29 below: inside only if the axes were swapped
	cout << "  " << (ellipse_ok ? "PASS" : "FAIL") << ": spot checks" << endl;
	if (!ellipse_ok) failures++;

	float ellipse_analytic = 3.14159265f * 30.f * 12.f;
	int ellipse_pixels = (int)ellipse.getOwnedPixels().size();
	cout << "  analytic area=" << ellipse_analytic << ", pixel count=" << ellipse_pixels << endl;
	bool ellipse_area_ok = fabs(ellipse_pixels - ellipse_analytic) < 0.05f * ellipse_analytic;
	cout << "  " << (ellipse_area_ok ? "PASS" : "FAIL") << endl;
	if (!ellipse_area_ok) failures++;

	bool ellipse_bounds_ok = ellipse.getMinX() == 30 && ellipse.getMaxX() == 91
		&& ellipse.getMinY() == 28 && ellipse.getMaxY() == 52;
	cout << "  " << (ellipse_bounds_ok ? "PASS" : "FAIL") << ": bounding box encloses it" << endl;
	if (!ellipse_bounds_ok) failures++;

	bool ellipse_refused = false;
	try { Ellipse2D flat(10.f, 10.f, 5.f, 0.f); }
	catch (std::string&) { ellipse_refused = true; }
	cout << "  " << (ellipse_refused ? "PASS" : "FAIL") << ": a semi-axis of zero is refused" << endl;
	if (!ellipse_refused) failures++;

	//--- practical use: masked POI queue ---
	cout << endl << "=== Practical use: masked POI queue from getOwnedPixels() ===" << endl;
	vector<POI2D> poi_queue;
	for (auto& px : circle.getOwnedPixels())
	{
		poi_queue.push_back(POI2D(px));
	}
	bool all_inside = true;
	for (auto& poi : poi_queue)
	{
		if (!circle.contains((int)poi.x, (int)poi.y)) all_inside = false;
	}
	cout << "  built " << poi_queue.size() << " POIs directly from the circle's owned pixels; all inside: " << (all_inside ? "yes" : "no") << endl;
	cout << "  " << (all_inside && poi_queue.size() == circle.getOwnedPixels().size() ? "PASS" : "FAIL") << endl;
	if (!(all_inside && poi_queue.size() == circle.getOwnedPixels().size())) failures++;

	//--- regression: a pre-closed ring (caller's own vertex array already repeats the first
	//point at the end -- a common convention, e.g. GeoJSON-style rings or a GUI ROI tool that
	//records the closing click back on the start point) must not turn contains() into an
	//unconditional "everything is inside". The constructor always appends vertex_x[0]/
	//vertex_y[0] itself to close the ring (see oc_shape.cpp), so a caller-supplied array that
	//ALREADY ends where it started creates a zero-length final edge between the input's own
	//last vertex and the constructor's freshly-appended closing vertex.
	cout << endl << "=== Pre-closed ring (duplicated closing vertex) must not corrupt contains() ===" << endl;
	vector<int> preclosed_x = { 10, 20, 20, 10, 10 }; //same square as above, closing point repeated
	vector<int> preclosed_y = { 10, 10, 20, 20, 10 };
	Polygon2D preclosed_square(preclosed_x, preclosed_y);

	bool preclosed_ok = preclosed_square.contains(15, 15)     //center: inside
		&& !preclosed_square.contains(1000, 1000)             //far outside: must NOT be swallowed
		&& !preclosed_square.contains(-500, -500)             //far outside, other direction
		&& !preclosed_square.contains(5, 15);                 //just outside, left of the square
	cout << "  " << (preclosed_ok ? "PASS" : "FAIL")
		<< ": a pre-closed ring's degenerate final edge doesn't make every pixel \"inside\"" << endl;
	if (!preclosed_ok) failures++;

	//--- boundary read-back: a Polygon2D must be readable, not only testable. AutoROI
	//(oc_speckle_quality.h) hands back a polygon it constructed internally, and a consumer
	//that can only ask contains() cannot draw, export or edit that boundary.
	cout << endl << "=== Vertex read-back (vertexX/vertexY) ===" << endl;
	const vector<int>& read_x = square.vertexX();
	const vector<int>& read_y = square.vertexY();

	//the closed form: numVertices() edges means numVertices()+1 stored points, the last
	//repeating the first
	bool readback_ok = square.numVertices() == (int)sq_x.size()
		&& read_x.size() == sq_x.size() + 1
		&& read_y.size() == sq_y.size() + 1
		&& read_x.back() == sq_x.front()
		&& read_y.back() == sq_y.front();
	for (size_t i = 0; i < sq_x.size(); i++)
	{
		if (read_x[i] != sq_x[i] || read_y[i] != sq_y[i]) readback_ok = false;
	}
	cout << "  read back " << square.numVertices() << " vertices as " << read_x.size()
		<< " closed points; matches what was given: " << (readback_ok ? "yes" : "no") << endl;
	cout << "  " << (readback_ok ? "PASS" : "FAIL") << endl;
	if (!readback_ok) failures++;

	//the same boundary rebuilt from the read-back open ring must behave identically -- the
	//round trip a GUI actually performs when it redraws or re-edits a detected region
	vector<int> round_x(read_x.begin(), read_x.end() - 1);
	vector<int> round_y(read_y.begin(), read_y.end() - 1);
	Polygon2D rebuilt(round_x, round_y);
	bool roundtrip_ok = rebuilt.contains(15, 15) && !rebuilt.contains(5, 15)
		&& rebuilt.getMinX() == square.getMinX() && rebuilt.getMaxX() == square.getMaxX()
		&& rebuilt.getMinY() == square.getMinY() && rebuilt.getMaxY() == square.getMaxY()
		&& rebuilt.getOwnedPixels().size() == square.getOwnedPixels().size();
	cout << "  " << (roundtrip_ok ? "PASS" : "FAIL")
		<< ": a polygon rebuilt from its own read-back vertices is the same region" << endl;
	if (!roundtrip_ok) failures++;

	//--- outlines that cross themselves as they like, against DICe's sum of angles ---
	cout << endl << "=== Any outline, against the angles it is seen under ===" << endl;
	int differ = 0, held = 0;
	unsigned int state = 7;
	auto next = [&state](int n) { state = state * 1103515245u + 12345u; return (int)((state >> 16) % (unsigned int)n); };
	for (int k = 0; k < 2000; k++)
	{
		vector<int> rx(3 + next(8)), ry(rx.size());
		for (size_t i = 0; i < rx.size(); i++) { rx[i] = next(25); ry[i] = next(25); }
		Polygon2D ring(rx, ry);
		for (int y = -1; y < 26; y++)
		{
			for (int x = -1; x < 26; x++)
			{
				bool on_edge = false;
				double angles = 0.0;
				for (size_t i = 0; i < rx.size(); i++)
				{
					const size_t j = (i + 1) % rx.size();
					const int ax = rx[i] - x, ay = ry[i] - y, bx = rx[j] - x, by = ry[j] - y;
					const int cross = ax * by - ay * bx, dot = ax * bx + ay * by;
					if (cross == 0 && dot <= 0) on_edge = true;
					angles += atan2((double)cross, (double)dot);
				}
				const bool expected = on_edge || fabs(angles) > 3.0;
				held += expected;
				differ += ring.contains(x, y) != expected;
			}
		}
	}
	cout << "  " << (differ == 0 && held > 100000 ? "PASS" : "FAIL") << ": " << differ << " pixels differ, of " << held << " inside" << endl;
	if (differ != 0 || held <= 100000) failures++;

	cout << endl << (failures == 0 ? "ALL CHECKS PASSED" : "SOME CHECKS FAILED") << " (" << failures << " failure(s))" << endl;
	return failures == 0 ? 0 : 1;
}
