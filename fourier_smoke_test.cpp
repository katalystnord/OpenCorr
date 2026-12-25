/*
 The transforms of oc_fourier.h against the definition, summed term by term, on arrays whose
 dimensions all differ: a square one is right also with its dimensions confused.
*/

#include <iostream>
#include <random>

#include "opencorr.h"

using namespace opencorr;
using namespace std;

typedef complex<float> Complex;

//by the definition; the sign is -1 forward
static vector<Complex> summed(const vector<int>& dims, const vector<Complex>& in, int sign)
{
	const int nz = dims.size() == 3 ? dims[0] : 1;
	const int ny = dims[dims.size() - 2];
	const int nx = dims.back();
	const double turn = sign * 2.0 * acos(-1.0);
	vector<Complex> out(in.size());
	for (int c = 0; c < nz; c++)
		for (int b = 0; b < ny; b++)
			for (int a = 0; a < nx; a++)
			{
				complex<double> sum = 0;
				for (int z = 0; z < nz; z++)
					for (int y = 0; y < ny; y++)
						for (int x = 0; x < nx; x++)
						{
							const double phase = turn * ((double)a * x / nx + (double)b * y / ny + (double)c * z / nz);
							sum += complex<double>(in[(z * ny + y) * nx + x]) * polar(1.0, phase);
						}
				out[(c * ny + b) * nx + a] = Complex(sum);
			}
	return out;
}

int main()
{
	int failures = 0;
	auto check = [&failures](bool ok, const string& what)
	{
		cout << (ok ? "[ok]   " : "[FAIL] ") << what << endl;
		failures += ok ? 0 : 1;
	};

	mt19937 random(11);
	normal_distribution<float> spread;
	for (const vector<int>& dims : { vector<int>{6, 10}, vector<int>{9, 7}, vector<int>{4, 6, 10}, vector<int>{3, 5, 7} })
	{
		string name;
		size_t size = 1;
		for (int dim : dims)
		{
			name += (name.empty() ? "" : " x ") + to_string(dim);
			size *= dim;
		}
		const int nx = dims.back();
		const int half = nx / 2 + 1;
		const size_t rows = size / nx;

		vector<float> real(size);
		vector<Complex> full(size);
		vector<Complex> mixed(size);
		for (size_t i = 0; i < size; i++)
		{
			full[i] = real[i] = spread(random);
			mixed[i] = Complex(spread(random), spread(random));
		}

		//the half spectrum of a real array, and back
		const vector<Complex> expected = summed(dims, full, -1);
		vector<Complex> spectrum(rows * half);
		fourier(dims, real.data(), spectrum.data());
		float worst = 0.f;
		for (size_t r = 0; r < rows; r++)
			for (int x = 0; x < half; x++)
				worst = max(worst, abs(spectrum[r * half + x] - expected[r * nx + x]));
		check(worst < 1e-4f, name + ": the spectrum is the sum it is defined as");

		vector<float> back(size);
		inverseFourier(dims, spectrum.data(), back.data());
		worst = 0.f;
		for (size_t i = 0; i < size; i++)
			worst = max(worst, abs(back[i] / size - real[i]));
		check(worst < 1e-5f, name + ": there and back is the same, times the number of elements");

		for (bool forward : { true, false })
		{
			const vector<Complex> sums = summed(dims, mixed, forward ? -1 : 1);
			vector<Complex> data = mixed;
			fourierInPlace(dims, data.data(), forward);
			worst = 0.f;
			for (size_t i = 0; i < size; i++)
				worst = max(worst, abs(data[i] - sums[i]));
			check(worst < 1e-4f, name + (forward ? ": in place, forward" : ": in place, backward"));
		}
	}

	cout << (failures == 0 ? "ALL PASSED" : "FAILED") << endl;
	return failures;
}
