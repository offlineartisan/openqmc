// SPDX-License-Identifier: Apache-2.0
// Copyright Contributors to the OpenQMC Project.

#include "frequency.h"

#include "abi.h"

#if !defined(__CUDACC__)
#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/task_arena.h>
#endif

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace
{

constexpr double pi = 3.14159265358979323846;
constexpr int directDftLimit = 16;

float mean(const float x[], int size)
{
	assert(size >= 0);

	float mean = 0;
	for(int i = 0; i < size; ++i)
	{
		const auto delta = x[i] - mean;
		const auto deltaOverN = delta / (i + 1);

		mean += deltaOverN;
	}

	return mean;
}

void normalise(float x[], int size)
{
	assert(size > 0);

	float min = x[0];
	float max = x[0];
	for(int i = 1; i < size; ++i)
	{
		min = std::min(x[i], min);
		max = std::max(x[i], max);
	}

	for(int i = 0; i < size; ++i)
	{
		x[i] = (x[i] - min) / (max - min);
	}
}

bool isPowerOfTwo(int n)
{
	const auto u = static_cast<unsigned int>(n);
	return n > 0 && (u & (u - 1U)) == 0U;
}

int nextPowerOfTwo(int n)
{
	int p = 1;
	while(p < n)
	{
		p *= 2;
	}

	return p;
}

int radix2SizeFor(int n)
{
	if(isPowerOfTwo(n))
	{
		return n;
	}
	if(n <= directDftLimit)
	{
		return 1;
	}
	return nextPowerOfTwo(2 * n - 1);
}

// Stack-only direct DFT for small non-power-of-two lengths (<= directDftLimit).
void executeSmallDirectDft(int n, const float* inReal, const float* inImag,
                           float* outReal, float* outImag, float scale)
{
	assert(n > 0 && n <= directDftLimit);

	float srcReal[directDftLimit];
	float srcImag[directDftLimit];
	for(int i = 0; i < n; ++i)
	{
		srcReal[i] = inReal[i];
		srcImag[i] = inImag[i];
	}

	float wCos[directDftLimit];
	float wSin[directDftLimit];
	const double stepAngle = 2.0 * pi / n;
	const double stepCos = std::cos(stepAngle);
	const double stepSin = std::sin(stepAngle);

	double curCos = 1.0;
	double curSin = 0.0;
	for(int k = 0; k < n; ++k)
	{
		wCos[k] = static_cast<float>(curCos);
		wSin[k] = static_cast<float>(curSin);
		const double nextCos = curCos * stepCos - curSin * stepSin;
		const double nextSin = curCos * stepSin + curSin * stepCos;
		curCos = nextCos;
		curSin = nextSin;
	}

	for(int i = 0; i < n; ++i)
	{
		float sumReal = 0.0f;
		float sumImag = 0.0f;
		int idx = 0;

		for(int j = 0; j < n; ++j)
		{
			const float c = wCos[idx];
			const float s = wSin[idx];
			const float rj = srcReal[j];
			const float ij = srcImag[j];

			sumReal += rj * c + ij * s;
			sumImag += -rj * s + ij * c;

			idx += i;
			if(idx >= n)
			{
				idx -= n;
			}
		}

		outReal[i] = sumReal * scale;
		outImag[i] = sumImag * scale;
	}
}

// Iterative radix-2 decimation-in-time Cooley-Tukey FFT plan.
struct Radix2Plan
{
	int size = 0;
	std::vector<int> bitRev;
	std::vector<float> twiddleReal;
	std::vector<float> twiddleImag;

	explicit Radix2Plan(int n)
	    : size(n), bitRev(static_cast<std::size_t>(n)),
	      twiddleReal(static_cast<std::size_t>(n)),
	      twiddleImag(static_cast<std::size_t>(n))
	{
		assert(isPowerOfTwo(n));

		unsigned int logN = 0;
		while((1U << logN) < static_cast<unsigned int>(n))
		{
			++logN;
		}

		for(unsigned int i = 0; i < static_cast<unsigned int>(n); ++i)
		{
			unsigned int rev = 0;
			unsigned int x = i;
			for(unsigned int b = 0; b < logN; ++b)
			{
				rev = (rev << 1U) | (x & 1U);
				x >>= 1U;
			}
			bitRev[static_cast<std::size_t>(i)] = static_cast<int>(rev);
		}

		// Store stage twiddles contiguously at [half, 2 * half) so each
		// butterfly pass reads stride-1 real/imaginary vectors.
		for(int half = 1; half < n; half *= 2)
		{
			const int stageLen = half * 2;
			const double angleStep = -2.0 * pi / stageLen;

			for(int k = 0; k < half; ++k)
			{
				const double angle = angleStep * k;
				const auto idx = static_cast<std::size_t>(half) +
				                 static_cast<std::size_t>(k);

				twiddleReal[idx] = static_cast<float>(std::cos(angle));
				twiddleImag[idx] = static_cast<float>(std::sin(angle));
			}
		}
	}

	void executeStages(float* real, float* imag) const
	{
		if(size >= 2)
		{
			for(int base = 0; base < size; base += 2)
			{
				const float ur = real[base];
				const float ui = imag[base];
				const float vr = real[base + 1];
				const float vi = imag[base + 1];

				real[base] = ur + vr;
				imag[base] = ui + vi;
				real[base + 1] = ur - vr;
				imag[base + 1] = ui - vi;
			}
		}

		if(size >= 4)
		{
			for(int base = 0; base < size; base += 4)
			{
				const float u0r = real[base];
				const float u0i = imag[base];
				const float v0r = real[base + 2];
				const float v0i = imag[base + 2];

				real[base] = u0r + v0r;
				imag[base] = u0i + v0i;
				real[base + 2] = u0r - v0r;
				imag[base + 2] = u0i - v0i;

				const float u1r = real[base + 1];
				const float u1i = imag[base + 1];
				const float v1r = real[base + 3];
				const float v1i = imag[base + 3];

				// Twiddle is -i: (v1r + i * v1i) * (-i) = v1i - i * v1r.
				real[base + 1] = u1r + v1i;
				imag[base + 1] = u1i - v1r;
				real[base + 3] = u1r - v1i;
				imag[base + 3] = u1i + v1r;
			}
		}

		for(int half = 4; half < size; half *= 2)
		{
			const int step = half * 2;
			const float* twRe = twiddleReal.data() + half;
			const float* twIm = twiddleImag.data() + half;

			for(int base = 0; base < size; base += step)
			{
				float* reA = real + base;
				float* imA = imag + base;
				float* reB = reA + half;
				float* imB = imA + half;

				for(int k = 0; k < half; ++k)
				{
					const float wr = twRe[k];
					const float wi = twIm[k];
					const float vr = reB[k];
					const float vi = imB[k];

					const float tr = wr * vr - wi * vi;
					const float ti = wr * vi + wi * vr;

					const float ur = reA[k];
					const float ui = imA[k];

					reA[k] = ur + tr;
					imA[k] = ui + ti;
					reB[k] = ur - tr;
					imB[k] = ui - ti;
				}
			}
		}
	}

	void executeInPlace(float* real, float* imag) const
	{
		for(int i = 0; i < size; ++i)
		{
			const int j = bitRev[static_cast<std::size_t>(i)];
			if(i < j)
			{
				std::swap(real[i], real[j]);
				std::swap(imag[i], imag[j]);
			}
		}

		executeStages(real, imag);
	}

	void executeOutOfPlace(const float* inReal, const float* inImag,
	                       float* outReal, float* outImag) const
	{
		for(int i = 0; i < size; ++i)
		{
			const int j = bitRev[static_cast<std::size_t>(i)];
			outReal[i] = inReal[j];
			outImag[i] = inImag[j];
		}

		executeStages(outReal, outImag);
	}
};

struct DftScratch
{
	std::vector<float> real;
	std::vector<float> imag;
};

// Reusable 1D forward DFT plan using radix-2 FFT for power-of-two sizes,
// direct precomputed twiddles for small non-power-of-two sizes, and
// Bluestein's chirp-z FFT for larger arbitrary sizes.
struct DftPlan1d
{
	int resolution = 0;
	bool pow2 = false;
	bool smallDirect = false;
	Radix2Plan radix2;
	std::vector<float> directCos;
	std::vector<float> directSin;
	std::vector<float> chirpReal;
	std::vector<float> chirpImag;
	std::vector<float> kernelReal;
	std::vector<float> kernelImag;

	explicit DftPlan1d(int n)
	    : resolution(n), pow2(isPowerOfTwo(n)),
	      smallDirect(!pow2 && n <= directDftLimit), radix2(radix2SizeFor(n))
	{
		assert(n > 0);

		if(pow2)
		{
			return;
		}

		if(smallDirect)
		{
			const auto nSize = static_cast<std::size_t>(n);
			directCos.resize(nSize);
			directSin.resize(nSize);
			const double stepAngle = 2.0 * pi / n;
			for(int k = 0; k < n; ++k)
			{
				const double angle = stepAngle * k;
				directCos[static_cast<std::size_t>(k)] =
				    static_cast<float>(std::cos(angle));
				directSin[static_cast<std::size_t>(k)] =
				    static_cast<float>(std::sin(angle));
			}
			return;
		}

		const auto nSize = static_cast<std::size_t>(n);
		const auto mSize = static_cast<std::size_t>(radix2.size);

		chirpReal.resize(nSize);
		chirpImag.resize(nSize);
		kernelReal.assign(mSize, 0.0f);
		kernelImag.assign(mSize, 0.0f);

		const auto twoN = 2 * static_cast<std::int64_t>(n);
		for(int i = 0; i < n; ++i)
		{
			const auto sq =
			    (static_cast<std::int64_t>(i) * static_cast<std::int64_t>(i)) %
			    twoN;
			const double angle = -pi * static_cast<double>(sq) / n;

			const auto cr = static_cast<float>(std::cos(angle));
			const auto ci = static_cast<float>(std::sin(angle));

			chirpReal[static_cast<std::size_t>(i)] = cr;
			chirpImag[static_cast<std::size_t>(i)] = ci;

			kernelReal[static_cast<std::size_t>(i)] = cr;
			kernelImag[static_cast<std::size_t>(i)] = -ci;

			if(i > 0)
			{
				const auto wrap = static_cast<std::size_t>(radix2.size - i);
				kernelReal[wrap] = cr;
				kernelImag[wrap] = -ci;
			}
		}

		radix2.executeInPlace(kernelReal.data(), kernelImag.data());
	}

	void execute(const float* inReal, const float* inImag, float* outReal,
	             float* outImag, float scale, DftScratch& scratch) const
	{
		if(resolution == 1)
		{
			outReal[0] = inReal[0] * scale;
			outImag[0] = inImag[0] * scale;
			return;
		}

		if(smallDirect)
		{
			float srcReal[directDftLimit];
			float srcImag[directDftLimit];
			for(int i = 0; i < resolution; ++i)
			{
				srcReal[i] = inReal[i];
				srcImag[i] = inImag[i];
			}

			for(int i = 0; i < resolution; ++i)
			{
				float sumReal = 0.0f;
				float sumImag = 0.0f;
				int idx = 0;

				for(int j = 0; j < resolution; ++j)
				{
					const float c = directCos[static_cast<std::size_t>(idx)];
					const float s = directSin[static_cast<std::size_t>(idx)];
					const float rj = srcReal[j];
					const float ij = srcImag[j];

					sumReal += rj * c + ij * s;
					sumImag += -rj * s + ij * c;

					idx += i;
					if(idx >= resolution)
					{
						idx -= resolution;
					}
				}

				outReal[i] = sumReal * scale;
				outImag[i] = sumImag * scale;
			}
			return;
		}

		if(pow2)
		{
			if(inReal == outReal || inImag == outImag)
			{
				if(inReal != outReal)
				{
					std::copy(inReal, inReal + resolution, outReal);
				}
				if(inImag != outImag)
				{
					std::copy(inImag, inImag + resolution, outImag);
				}
				radix2.executeInPlace(outReal, outImag);
			}
			else
			{
				radix2.executeOutOfPlace(inReal, inImag, outReal, outImag);
			}

			if(scale != 1.0f)
			{
				for(int i = 0; i < resolution; ++i)
				{
					outReal[i] *= scale;
					outImag[i] *= scale;
				}
			}

			return;
		}

		const int m = radix2.size;
		const auto mSize = static_cast<std::size_t>(m);
		if(scratch.real.size() < mSize)
		{
			scratch.real.resize(mSize);
			scratch.imag.resize(mSize);
		}

		float* bufRe = scratch.real.data();
		float* bufIm = scratch.imag.data();

		for(int i = 0; i < resolution; ++i)
		{
			const float xr = inReal[i];
			const float xi = inImag[i];
			const float cr = chirpReal[static_cast<std::size_t>(i)];
			const float ci = chirpImag[static_cast<std::size_t>(i)];

			bufRe[i] = xr * cr - xi * ci;
			bufIm[i] = xr * ci + xi * cr;
		}

		std::fill(bufRe + resolution, bufRe + m, 0.0f);
		std::fill(bufIm + resolution, bufIm + m, 0.0f);

		radix2.executeInPlace(bufRe, bufIm);

		// Multiply by transformed chirp kernel and conjugate for inverse FFT.
		for(int i = 0; i < m; ++i)
		{
			const float ar = bufRe[i];
			const float ai = bufIm[i];
			const float br = kernelReal[static_cast<std::size_t>(i)];
			const float bi = kernelImag[static_cast<std::size_t>(i)];

			bufRe[i] = ar * br - ai * bi;
			bufIm[i] = -(ar * bi + ai * br);
		}

		radix2.executeInPlace(bufRe, bufIm);

		const float combinedScale = scale / static_cast<float>(m);
		for(int i = 0; i < resolution; ++i)
		{
			const float ar = bufRe[i] * combinedScale;
			const float ai = -bufIm[i] * combinedScale;
			const float cr = chirpReal[static_cast<std::size_t>(i)];
			const float ci = chirpImag[static_cast<std::size_t>(i)];

			outReal[i] = ar * cr - ai * ci;
			outImag[i] = ar * ci + ai * cr;
		}
	}
};

void fillTrigSeries(double coord, int count, double halfRes, float* outCos,
                    float* outSin, int stride)
{
	const double stepAngle = -2.0 * pi * coord;
	const double stepCos = std::cos(stepAngle);
	const double stepSin = std::sin(stepAngle);

	double curRe = 1.0;
	double curIm = 0.0;

	for(int idx = 0; idx < count; ++idx)
	{
		// Re-anchor every 64 steps to keep double recurrence error below float
		// precision even at large resolutions.
		if((idx % 64) == 0)
		{
			const double angle = -2.0 * pi * (idx - halfRes) * coord;
			curRe = std::cos(angle);
			curIm = std::sin(angle);
		}
		else
		{
			const double nextRe = curRe * stepCos - curIm * stepSin;
			const double nextIm = curRe * stepSin + curIm * stepCos;
			curRe = nextRe;
			curIm = nextIm;
		}

		const auto offset = static_cast<std::size_t>(idx) * stride;
		outCos[offset] = static_cast<float>(curRe);
		outSin[offset] = static_cast<float>(curIm);
	}
}

void accumulateContinuousRange(int sBegin, int sEnd, int nsamples, int ndims,
                               int depthA, int depthB, int resolution,
                               const float* in, float* spectrum,
                               bool parallelizeBlocks)
{
	const auto resSize = static_cast<std::size_t>(resolution);
	const int halfX = resolution / 2 + 1;
	const auto halfXSize = static_cast<std::size_t>(halfX);
	const double halfRes = resolution * 0.5;
	const float invSamples = 1.0f / static_cast<float>(nsamples);

	constexpr int sampleTile = 256;
	constexpr int yTile = 64;

	const int maxTile = std::min(nsamples, sampleTile);
	const bool multiTile = nsamples > sampleTile;

	std::vector<float> cxTable(halfXSize * static_cast<std::size_t>(maxTile));
	std::vector<float> sxTable(halfXSize * static_cast<std::size_t>(maxTile));
	std::vector<float> cyTable(static_cast<std::size_t>(maxTile) * resSize);
	std::vector<float> syTable(static_cast<std::size_t>(maxTile) * resSize);

	std::vector<float> fxAccum;
	std::vector<float> fyAccum;
	if(multiTile)
	{
		fxAccum.resize(halfXSize * resSize);
		fyAccum.resize(halfXSize * resSize);
	}

	const int topCount = resolution - halfX;
	std::vector<float> fxTop(static_cast<std::size_t>(topCount));
	std::vector<float> fyTop(static_cast<std::size_t>(topCount));

	const int xBlocks = (halfX + 3) / 4;

	for(int s = sBegin; s < sEnd; ++s)
	{
		if(multiTile)
		{
			std::fill(fxAccum.begin(), fxAccum.end(), 0.0f);
			std::fill(fyAccum.begin(), fyAccum.end(), 0.0f);
		}
		std::fill(fxTop.begin(), fxTop.end(), 0.0f);
		std::fill(fyTop.begin(), fyTop.end(), 0.0f);

		const auto seqOffset = static_cast<std::size_t>(nsamples) * ndims * s;

		for(int i0 = 0; i0 < nsamples; i0 += sampleTile)
		{
			const int tileLen = std::min(sampleTile, nsamples - i0);
			const bool firstTile = (i0 == 0);
			const bool lastTile = (i0 + tileLen == nsamples);

			for(int k = 0; k < tileLen; ++k)
			{
				const auto sampleOffset =
				    seqOffset + static_cast<std::size_t>(ndims) * (i0 + k);
				const double px = in[sampleOffset + depthA];
				const double py = in[sampleOffset + depthB];

				fillTrigSeries(px, halfX, halfRes, cxTable.data() + k,
				               sxTable.data() + k, tileLen);
				fillTrigSeries(
				    py, resolution, halfRes,
				    cyTable.data() + static_cast<std::size_t>(k) * resSize,
				    syTable.data() + static_cast<std::size_t>(k) * resSize, 1);
			}

			auto processBlocks = [&](int blockBegin, int blockEnd) {
				for(int xb = blockBegin; xb < blockEnd; ++xb)
				{
					const int xBase = xb * 4;
					const int rows = std::min(4, halfX - xBase);

					if(rows == 4)
					{
						const float* cx0 =
						    cxTable.data() +
						    static_cast<std::size_t>(xBase + 0) * tileLen;
						const float* sx0 =
						    sxTable.data() +
						    static_cast<std::size_t>(xBase + 0) * tileLen;
						const float* cx1 =
						    cxTable.data() +
						    static_cast<std::size_t>(xBase + 1) * tileLen;
						const float* sx1 =
						    sxTable.data() +
						    static_cast<std::size_t>(xBase + 1) * tileLen;
						const float* cx2 =
						    cxTable.data() +
						    static_cast<std::size_t>(xBase + 2) * tileLen;
						const float* sx2 =
						    sxTable.data() +
						    static_cast<std::size_t>(xBase + 2) * tileLen;
						const float* cx3 =
						    cxTable.data() +
						    static_cast<std::size_t>(xBase + 3) * tileLen;
						const float* sx3 =
						    sxTable.data() +
						    static_cast<std::size_t>(xBase + 3) * tileLen;

						for(int y0 = 0; y0 < resolution; y0 += yTile)
						{
							const int yLen = std::min(yTile, resolution - y0);

							float fx0[yTile];
							float fy0[yTile];
							float fx1[yTile];
							float fy1[yTile];
							float fx2[yTile];
							float fy2[yTile];
							float fx3[yTile];
							float fy3[yTile];

							if(firstTile)
							{
								for(int dy = 0; dy < yLen; ++dy)
								{
									fx0[dy] = 0.0f;
									fy0[dy] = 0.0f;
									fx1[dy] = 0.0f;
									fy1[dy] = 0.0f;
									fx2[dy] = 0.0f;
									fy2[dy] = 0.0f;
									fx3[dy] = 0.0f;
									fy3[dy] = 0.0f;
								}
							}
							else
							{
								const auto off0 =
								    static_cast<std::size_t>(xBase + 0) *
								        resSize +
								    y0;
								const auto off1 = off0 + resSize;
								const auto off2 = off1 + resSize;
								const auto off3 = off2 + resSize;

								for(int dy = 0; dy < yLen; ++dy)
								{
									fx0[dy] = fxAccum[off0 + dy];
									fy0[dy] = fyAccum[off0 + dy];
									fx1[dy] = fxAccum[off1 + dy];
									fy1[dy] = fyAccum[off1 + dy];
									fx2[dy] = fxAccum[off2 + dy];
									fy2[dy] = fyAccum[off2 + dy];
									fx3[dy] = fxAccum[off3 + dy];
									fy3[dy] = fyAccum[off3 + dy];
								}
							}

							for(int k = 0; k < tileLen; ++k)
							{
								const float a0 = cx0[k];
								const float b0 = sx0[k];
								const float a1 = cx1[k];
								const float b1 = sx1[k];
								const float a2 = cx2[k];
								const float b2 = sx2[k];
								const float a3 = cx3[k];
								const float b3 = sx3[k];

								const float* cy =
								    cyTable.data() +
								    static_cast<std::size_t>(k) * resSize + y0;
								const float* sy =
								    syTable.data() +
								    static_cast<std::size_t>(k) * resSize + y0;

								for(int dy = 0; dy < yLen; ++dy)
								{
									const float c = cy[dy];
									const float sn = sy[dy];

									fx0[dy] += a0 * c - b0 * sn;
									fy0[dy] += b0 * c + a0 * sn;
									fx1[dy] += a1 * c - b1 * sn;
									fy1[dy] += b1 * c + a1 * sn;
									fx2[dy] += a2 * c - b2 * sn;
									fy2[dy] += b2 * c + a2 * sn;
									fx3[dy] += a3 * c - b3 * sn;
									fy3[dy] += b3 * c + a3 * sn;
								}
							}

							const float* fxPtrs[4] = {fx0, fx1, fx2, fx3};
							const float* fyPtrs[4] = {fy0, fy1, fy2, fy3};

							for(int r = 0; r < 4; ++r)
							{
								const int x = xBase + r;
								const auto rowOff =
								    static_cast<std::size_t>(x) * resSize + y0;

								if(!lastTile)
								{
									for(int dy = 0; dy < yLen; ++dy)
									{
										fxAccum[rowOff + dy] = fxPtrs[r][dy];
										fyAccum[rowOff + dy] = fyPtrs[r][dy];
									}
								}
								else
								{
									const bool mirrorX =
									    (x >= 1 && x < resolution - x);
									const auto mirrorRow =
									    mirrorX ? static_cast<std::size_t>(
									                  resolution - x) *
									                  resSize
										        : std::size_t{0};

									for(int dy = 0; dy < yLen; ++dy)
									{
										const float rx = fxPtrs[r][dy];
										const float ry = fyPtrs[r][dy];
										const float val =
										    (rx * rx + ry * ry) * invSamples;

										spectrum[rowOff + dy] += val;

										const int y = y0 + dy;
										if(mirrorX && y >= 1)
										{
											spectrum[mirrorRow +
											         (resolution - y)] += val;
										}
									}
								}
							}
						}
					}
					else
					{
						for(int r = 0; r < rows; ++r)
						{
							const int x = xBase + r;
							const float* cx =
							    cxTable.data() +
							    static_cast<std::size_t>(x) * tileLen;
							const float* sx =
							    sxTable.data() +
							    static_cast<std::size_t>(x) * tileLen;
							const bool mirrorX = (x >= 1 && x < resolution - x);
							const auto mirrorRow =
							    mirrorX
							        ? static_cast<std::size_t>(resolution - x) *
							              resSize
							        : std::size_t{0};

							for(int y0 = 0; y0 < resolution; y0 += yTile)
							{
								const int yLen =
								    std::min(yTile, resolution - y0);
								const auto rowOff =
								    static_cast<std::size_t>(x) * resSize + y0;

								float fx[yTile];
								float fy[yTile];

								if(firstTile)
								{
									for(int dy = 0; dy < yLen; ++dy)
									{
										fx[dy] = 0.0f;
										fy[dy] = 0.0f;
									}
								}
								else
								{
									for(int dy = 0; dy < yLen; ++dy)
									{
										fx[dy] = fxAccum[rowOff + dy];
										fy[dy] = fyAccum[rowOff + dy];
									}
								}

								for(int k = 0; k < tileLen; ++k)
								{
									const float a = cx[k];
									const float b = sx[k];
									const float* cy =
									    cyTable.data() +
									    static_cast<std::size_t>(k) * resSize +
									    y0;
									const float* sy =
									    syTable.data() +
									    static_cast<std::size_t>(k) * resSize +
									    y0;

									for(int dy = 0; dy < yLen; ++dy)
									{
										const float c = cy[dy];
										const float sn = sy[dy];

										fx[dy] += a * c - b * sn;
										fy[dy] += b * c + a * sn;
									}
								}

								if(!lastTile)
								{
									for(int dy = 0; dy < yLen; ++dy)
									{
										fxAccum[rowOff + dy] = fx[dy];
										fyAccum[rowOff + dy] = fy[dy];
									}
								}
								else
								{
									for(int dy = 0; dy < yLen; ++dy)
									{
										const float rx = fx[dy];
										const float ry = fy[dy];
										const float val =
										    (rx * rx + ry * ry) * invSamples;

										spectrum[rowOff + dy] += val;

										const int y = y0 + dy;
										if(mirrorX && y >= 1)
										{
											spectrum[mirrorRow +
											         (resolution - y)] += val;
										}
									}
								}
							}
						}
					}
				}
			};

#if defined(__CUDACC__)
			(void)parallelizeBlocks;
			processBlocks(0, xBlocks);
#else
			if(parallelizeBlocks && xBlocks > 1)
			{
				oneapi::tbb::parallel_for(
				    oneapi::tbb::blocked_range<int>(0, xBlocks),
				    [&](const oneapi::tbb::blocked_range<int>& r) {
					    processBlocks(r.begin(), r.end());
				    });
			}
			else
			{
				processBlocks(0, xBlocks);
			}
#endif

			// Complete the unmatched y = 0 column for x in [halfX, resolution)
			// using Cx[resolution - x] = Cx[x], Sx[resolution - x] = -Sx[x].
			for(int t = 0; t < topCount; ++t)
			{
				const int x = halfX + t;
				const int xm = resolution - x;
				const float* cx =
				    cxTable.data() + static_cast<std::size_t>(xm) * tileLen;
				const float* sx =
				    sxTable.data() + static_cast<std::size_t>(xm) * tileLen;

				float rx = fxTop[static_cast<std::size_t>(t)];
				float ry = fyTop[static_cast<std::size_t>(t)];

				for(int k = 0; k < tileLen; ++k)
				{
					const float c =
					    cyTable[static_cast<std::size_t>(k) * resSize];
					const float sn =
					    syTable[static_cast<std::size_t>(k) * resSize];
					const float a = cx[k];
					const float b = -sx[k];

					rx += a * c - b * sn;
					ry += b * c + a * sn;
				}

				fxTop[static_cast<std::size_t>(t)] = rx;
				fyTop[static_cast<std::size_t>(t)] = ry;

				if(lastTile)
				{
					spectrum[static_cast<std::size_t>(x) * resSize] +=
					    (rx * rx + ry * ry) * invSamples;
				}
			}
		}
	}
}

void discrete2dWithPlan(int resolution, const DftPlan1d& plan,
                        DftScratch& scratch, float* realTemp1, float* realTemp2,
                        float* imaginaryTemp1, float* imaginaryTemp2,
                        const float* in, float* out)
{
	const int npixels = resolution * resolution;
	const auto npixelsSize = static_cast<std::size_t>(npixels);
	const auto resSize = static_cast<std::size_t>(resolution);
	const float average = mean(in, npixels);

	std::fill(imaginaryTemp1, imaginaryTemp1 + npixelsSize, 0.0f);

	for(int y = 0; y < resolution; ++y)
	{
		const auto rowOff = static_cast<std::size_t>(y) * resSize;
		for(int x = 0; x < resolution; ++x)
		{
			const float sign = ((x + y) % 2) == 0 ? 1.0f : -1.0f;
			realTemp1[rowOff + x] = (in[rowOff + x] - average) * sign;
		}
	}

	for(int i = 0; i < resolution; ++i)
	{
		const auto index = static_cast<std::size_t>(i) * resSize;

		plan.execute(&realTemp1[index], &imaginaryTemp1[index],
		             &realTemp2[index], &imaginaryTemp2[index], 1.0f, scratch);
	}

	constexpr int tile = 32;
	for(int y0 = 0; y0 < resolution; y0 += tile)
	{
		const int yEnd = std::min(y0 + tile, resolution);
		for(int x0 = 0; x0 < resolution; x0 += tile)
		{
			const int xEnd = std::min(x0 + tile, resolution);
			for(int y = y0; y < yEnd; ++y)
			{
				const auto srcRow = static_cast<std::size_t>(y) * resSize;
				for(int x = x0; x < xEnd; ++x)
				{
					const auto dstIdx =
					    static_cast<std::size_t>(x) * resSize + y;
					realTemp1[dstIdx] = realTemp2[srcRow + x];
					imaginaryTemp1[dstIdx] = imaginaryTemp2[srcRow + x];
				}
			}
		}
	}

	for(int i = 0; i < resolution; ++i)
	{
		const auto index = static_cast<std::size_t>(i) * resSize;

		plan.execute(&realTemp1[index], &imaginaryTemp1[index],
		             &realTemp2[index], &imaginaryTemp2[index], 1.0f, scratch);
	}

	const float invScale = 1.0f / static_cast<float>(npixels);
	for(int i = 0; i < npixels; ++i)
	{
		const auto idx = static_cast<std::size_t>(i);
		const float r = realTemp2[idx] * invScale;
		const float im = imaginaryTemp2[idx] * invScale;

		out[i] = std::log(std::sqrt(r * r + im * im) + 1.0f);
	}

	normalise(out, npixels);
}

} // namespace

// Based on 'Accurate Spectral Analysis of Two-Dimensional Point Sets' by
// Thomas Schlömer and Oliver Deussen. The oqmc_frequency_continuous algorithm
// computes the exact Fourier transform for a point set, removing the need to
// discretise the data into pixels.
OQMC_CABI bool oqmc_frequency_continuous(int nsequences, int nsamples,
                                         int ndims, int depthA, int depthB,
                                         int resolution, const float* in,
                                         float* out)
{
	assert(nsequences >= 0);
	assert(nsamples >= 0);
	assert(ndims >= 0);
	assert(depthA >= 0);
	assert(depthB >= 0);
	assert(resolution >= 0);
	assert(in);
	assert(out);

	if(resolution == 0)
	{
		return true;
	}

	const auto resSize = static_cast<std::size_t>(resolution);
	const auto npixels = resSize * resSize;

	if(nsequences == 0 || nsamples == 0)
	{
		const float nanVal = std::numeric_limits<float>::quiet_NaN();
		std::fill(out, out + npixels, nanVal);
		return true;
	}

	// Factor exp(-i * 2 * pi * (dx * x + dy * y)) into separable 1D tables
	// Ax(x, i) * By(y, i) and exploit Hermitian symmetry |F(-dx, -dy)|^2 ==
	// |F(dx, dy)|^2 so only x in [0, resolution / 2] needs full evaluation.
	// Store spectrum in [x * resolution + y] layout so each worker updates
	// contiguous rows without false sharing.
	std::vector<float> spectrum(npixels, 0.0f);

#if defined(__CUDACC__)
	accumulateContinuousRange(0, nsequences, nsamples, ndims, depthA, depthB,
	                          resolution, in, spectrum.data(), false);
#else
	const int concurrency =
	    std::max(1, oneapi::tbb::this_task_arena::max_concurrency());
	constexpr std::size_t maxTaskScratchBytes = 32U * 1024U * 1024U;
	const std::size_t spectrumBytes = npixels * sizeof(float);
	const int maxTaskBuffers =
	    spectrumBytes > 0
	        ? static_cast<int>(maxTaskScratchBytes / spectrumBytes)
	        : 1;
	const int numTasks =
	    std::max(1, std::min({nsequences, concurrency, maxTaskBuffers}));

	if(numTasks > 1)
	{
		std::vector<float> taskSpectra(
		    static_cast<std::size_t>(numTasks) * npixels, 0.0f);

		oneapi::tbb::parallel_for(
		    oneapi::tbb::blocked_range<int>(0, numTasks, 1),
		    [&](const oneapi::tbb::blocked_range<int>& r) {
			    for(int task = r.begin(); task < r.end(); ++task)
			    {
				    const int sBegin = (task * nsequences) / numTasks;
				    const int sEnd = ((task + 1) * nsequences) / numTasks;
				    float* localSpectrum =
				        taskSpectra.data() +
				        static_cast<std::size_t>(task) * npixels;

				    accumulateContinuousRange(sBegin, sEnd, nsamples, ndims,
					                          depthA, depthB, resolution, in,
					                          localSpectrum, false);
			    }
		    });

		for(int task = 0; task < numTasks; ++task)
		{
			const float* localSpectrum =
			    taskSpectra.data() + static_cast<std::size_t>(task) * npixels;
			for(std::size_t idx = 0; idx < npixels; ++idx)
			{
				spectrum[idx] += localSpectrum[idx];
			}
		}
	}
	else
	{
		accumulateContinuousRange(0, nsequences, nsamples, ndims, depthA,
		                          depthB, resolution, in, spectrum.data(),
		                          concurrency > 1);
	}
#endif

	const float invSequences = 1.0f / static_cast<float>(nsequences);
	for(int y = 0; y < resolution; ++y)
	{
		float* outRow = out + static_cast<std::size_t>(y) * resSize;
		for(int x = 0; x < resolution; ++x)
		{
			const float average =
			    spectrum[static_cast<std::size_t>(x) * resSize + y] *
			    invSequences;
			outRow[x] = std::log2(1.0f + 0.5f * average);
		}
	}

	return true;
}

OQMC_CABI bool oqmc_frequency_discrete_1d(int resolution, const float* inReal,
                                          const float* inImaginary,
                                          float* outReal, float* outImaginary)
{
	assert(resolution >= 0);
	assert(inReal);
	assert(inImaginary);
	assert(outReal);
	assert(outImaginary);

	if(resolution == 0)
	{
		return true;
	}

	if(resolution == 1)
	{
		outReal[0] = inReal[0];
		outImaginary[0] = inImaginary[0];
		return true;
	}

	if(resolution == 2)
	{
		const float r0 = inReal[0];
		const float i0 = inImaginary[0];
		const float r1 = inReal[1];
		const float i1 = inImaginary[1];

		outReal[0] = (r0 + r1) * 0.5f;
		outImaginary[0] = (i0 + i1) * 0.5f;
		outReal[1] = (r0 - r1) * 0.5f;
		outImaginary[1] = (i0 - i1) * 0.5f;
		return true;
	}

	if(resolution == 4)
	{
		const float r0 = inReal[0];
		const float i0 = inImaginary[0];
		const float r1 = inReal[1];
		const float i1 = inImaginary[1];
		const float r2 = inReal[2];
		const float i2 = inImaginary[2];
		const float r3 = inReal[3];
		const float i3 = inImaginary[3];

		const float a0r = r0 + r2;
		const float a0i = i0 + i2;
		const float a1r = r0 - r2;
		const float a1i = i0 - i2;
		const float b0r = r1 + r3;
		const float b0i = i1 + i3;
		const float b1r = r1 - r3;
		const float b1i = i1 - i3;

		outReal[0] = (a0r + b0r) * 0.25f;
		outImaginary[0] = (a0i + b0i) * 0.25f;
		outReal[1] = (a1r + b1i) * 0.25f;
		outImaginary[1] = (a1i - b1r) * 0.25f;
		outReal[2] = (a0r - b0r) * 0.25f;
		outImaginary[2] = (a0i - b0i) * 0.25f;
		outReal[3] = (a1r - b1i) * 0.25f;
		outImaginary[3] = (a1i + b1r) * 0.25f;
		return true;
	}

	const float invResolution = 1.0f / static_cast<float>(resolution);

	if(!isPowerOfTwo(resolution) && resolution <= directDftLimit)
	{
		executeSmallDirectDft(resolution, inReal, inImaginary, outReal,
		                      outImaginary, invResolution);
		return true;
	}

	const DftPlan1d plan(resolution);
	DftScratch scratch;

	plan.execute(inReal, inImaginary, outReal, outImaginary, invResolution,
	             scratch);

	return true;
}

OQMC_CABI bool oqmc_frequency_discrete_2d(int resolution, const float* in,
                                          float* out)
{
	assert(resolution >= 0);
	assert(in);
	assert(out);

	if(resolution == 0)
	{
		return true;
	}

	const auto npixelsSize = static_cast<std::size_t>(resolution) * resolution;

	std::vector<float> realTemp1(npixelsSize);
	std::vector<float> realTemp2(npixelsSize);
	std::vector<float> imaginaryTemp1(npixelsSize);
	std::vector<float> imaginaryTemp2(npixelsSize);

	const DftPlan1d plan(resolution);
	DftScratch scratch;

	discrete2dWithPlan(resolution, plan, scratch, realTemp1.data(),
	                   realTemp2.data(), imaginaryTemp1.data(),
	                   imaginaryTemp2.data(), in, out);

	return true;
}

OQMC_CABI bool oqmc_frequency_discrete_3d(int resolution, int depth,
                                          const float* in, float* out)
{
	assert(resolution >= 0);
	assert(depth >= 0);
	assert(in);
	assert(out);

	if(resolution == 0 || depth == 0)
	{
		return true;
	}

	const auto size = static_cast<std::size_t>(resolution) *
	                  static_cast<std::size_t>(resolution);

	std::vector<float> realTemp1(size);
	std::vector<float> realTemp2(size);
	std::vector<float> imaginaryTemp1(size);
	std::vector<float> imaginaryTemp2(size);

	const DftPlan1d plan(resolution);
	DftScratch scratch;

	for(int i = 0; i < depth; ++i)
	{
		discrete2dWithPlan(resolution, plan, scratch, realTemp1.data(),
		                   realTemp2.data(), imaginaryTemp1.data(),
		                   imaginaryTemp2.data(), in + i * size,
		                   out + i * size);
	}

	return true;
}
