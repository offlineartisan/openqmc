// SPDX-License-Identifier: Apache-2.0
// Copyright Contributors to the OpenQMC Project.

#include <frequency.h>
#include <oqmc/float.h>
#include <oqmc/pcg.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace
{

constexpr double pi = 3.14159265358979323846;

float deterministicFloat(std::uint32_t seed)
{
	return oqmc::uintToFloat(oqmc::pcg::hash(seed));
}

void referenceDiscrete1d(int resolution, const float* inReal,
                         const float* inImag, float* outReal, float* outImag)
{
	const double invRes = 1.0 / resolution;

	for(int i = 0; i < resolution; ++i)
	{
		const double constant = 2.0 * pi * i * invRes;
		double sumReal = 0.0;
		double sumImag = 0.0;

		for(int j = 0; j < resolution; ++j)
		{
			const double cosine = std::cos(j * constant);
			const double sine = std::sin(j * constant);

			sumReal += inReal[j] * cosine + inImag[j] * sine;
			sumImag += -inReal[j] * sine + inImag[j] * cosine;
		}

		outReal[i] = static_cast<float>(sumReal * invRes);
		outImag[i] = static_cast<float>(sumImag * invRes);
	}
}

void referenceDiscrete2d(int resolution, const float* in, float* out)
{
	const int npixels = resolution * resolution;
	const auto npixelsSize = static_cast<std::size_t>(npixels);

	float avg = 0.0f;
	for(int i = 0; i < npixels; ++i)
	{
		avg += (in[i] - avg) / static_cast<float>(i + 1);
	}

	std::vector<float> real1(npixelsSize);
	std::vector<float> real2(npixelsSize);
	std::vector<float> imag1(npixelsSize, 0.0f);
	std::vector<float> imag2(npixelsSize);

	for(int i = 0; i < npixels; ++i)
	{
		const int x = i % resolution;
		const int y = i / resolution;
		real1[static_cast<std::size_t>(i)] =
		    (in[i] - avg) * std::pow(-1.0f, static_cast<float>(x + y));
	}

	for(int i = 0; i < resolution; ++i)
	{
		const int idx = i * resolution;
		referenceDiscrete1d(resolution, &real1[static_cast<std::size_t>(idx)],
		                    &imag1[static_cast<std::size_t>(idx)],
		                    &real2[static_cast<std::size_t>(idx)],
		                    &imag2[static_cast<std::size_t>(idx)]);
	}

	for(int i = 0; i < npixels; ++i)
	{
		const auto idx = static_cast<std::size_t>(i % resolution) *
		                     static_cast<std::size_t>(resolution) +
		                 static_cast<std::size_t>(i / resolution);
		real1[static_cast<std::size_t>(i)] = real2[idx];
		imag1[static_cast<std::size_t>(i)] = imag2[idx];
	}

	for(int i = 0; i < resolution; ++i)
	{
		const int idx = i * resolution;
		referenceDiscrete1d(resolution, &real1[static_cast<std::size_t>(idx)],
		                    &imag1[static_cast<std::size_t>(idx)],
		                    &real2[static_cast<std::size_t>(idx)],
		                    &imag2[static_cast<std::size_t>(idx)]);
	}

	float minVal = 0.0f;
	float maxVal = 0.0f;
	for(int i = 0; i < npixels; ++i)
	{
		const auto idx = static_cast<std::size_t>(i);
		const float r = real2[idx];
		const float im = imag2[idx];
		const float val = std::log(std::sqrt(r * r + im * im) + 1.0f);
		out[i] = val;
		if(i == 0)
		{
			minVal = val;
			maxVal = val;
		}
		else
		{
			minVal = std::min(minVal, val);
			maxVal = std::max(maxVal, val);
		}
	}

	for(int i = 0; i < npixels; ++i)
	{
		out[i] = (out[i] - minVal) / (maxVal - minVal);
	}
}

void referenceContinuous(int nsequences, int nsamples, int ndims, int depthA,
                         int depthB, int resolution, const float* in,
                         float* out)
{
	for(int x = 0; x < resolution; ++x)
	{
		for(int y = 0; y < resolution; ++y)
		{
			const double dx = x - resolution / 2.0;
			const double dy = y - resolution / 2.0;

			double spectrum = 0.0;
			for(int s = 0; s < nsequences; ++s)
			{
				double fx = 0.0;
				double fy = 0.0;
				for(int i = 0; i < nsamples; ++i)
				{
					const auto index =
					    static_cast<std::size_t>(nsamples) * ndims * s +
					    static_cast<std::size_t>(ndims) * i;
					const double px = in[index + depthA];
					const double py = in[index + depthB];
					const double angle = -2.0 * pi * (dx * px + dy * py);

					fx += std::cos(angle);
					fy += std::sin(angle);
				}
				spectrum += (fx * fx + fy * fy) / nsamples;
			}

			const double average = spectrum / nsequences;
			out[x + y * resolution] =
			    static_cast<float>(std::log2(1.0 + 0.5 * average));
		}
	}
}

TEST(FrequencyTest, Discrete1dPowerOfTwo)
{
	constexpr int sizes[] = {1, 2, 4, 8, 16, 32, 64, 128, 256};

	for(int n : sizes)
	{
		const auto nSize = static_cast<std::size_t>(n);
		std::vector<float> inReal(nSize);
		std::vector<float> inImag(nSize);
		for(int i = 0; i < n; ++i)
		{
			inReal[static_cast<std::size_t>(i)] =
			    deterministicFloat(
			        static_cast<std::uint32_t>(n * 1000 + i * 2)) *
			        2.0f -
			    1.0f;
			inImag[static_cast<std::size_t>(i)] =
			    deterministicFloat(
			        static_cast<std::uint32_t>(n * 1000 + i * 2 + 1)) *
			        2.0f -
			    1.0f;
		}

		std::vector<float> actualReal(nSize);
		std::vector<float> actualImag(nSize);
		std::vector<float> expectedReal(nSize);
		std::vector<float> expectedImag(nSize);

		EXPECT_TRUE(oqmc_frequency_discrete_1d(n, inReal.data(), inImag.data(),
		                                       actualReal.data(),
		                                       actualImag.data()));
		referenceDiscrete1d(n, inReal.data(), inImag.data(),
		                    expectedReal.data(), expectedImag.data());

		for(int i = 0; i < n; ++i)
		{
			const auto idx = static_cast<std::size_t>(i);
			EXPECT_NEAR(actualReal[idx], expectedReal[idx], 1e-5f);
			EXPECT_NEAR(actualImag[idx], expectedImag[idx], 1e-5f);
		}
	}
}

TEST(FrequencyTest, Discrete1dNonPowerOfTwo)
{
	constexpr int sizes[] = {
	    3, 5, 6, 7, 9, 12, 15, 17, 24, 31, 50, 63, 100, 127, 255, 500,
	};

	for(int n : sizes)
	{
		const auto nSize = static_cast<std::size_t>(n);
		std::vector<float> inReal(nSize);
		std::vector<float> inImag(nSize);
		for(int i = 0; i < n; ++i)
		{
			inReal[static_cast<std::size_t>(i)] =
			    deterministicFloat(
			        static_cast<std::uint32_t>(n * 2000 + i * 2)) *
			        2.0f -
			    1.0f;
			inImag[static_cast<std::size_t>(i)] =
			    deterministicFloat(
			        static_cast<std::uint32_t>(n * 2000 + i * 2 + 1)) *
			        2.0f -
			    1.0f;
		}

		std::vector<float> actualReal(nSize);
		std::vector<float> actualImag(nSize);
		std::vector<float> expectedReal(nSize);
		std::vector<float> expectedImag(nSize);

		EXPECT_TRUE(oqmc_frequency_discrete_1d(n, inReal.data(), inImag.data(),
		                                       actualReal.data(),
		                                       actualImag.data()));
		referenceDiscrete1d(n, inReal.data(), inImag.data(),
		                    expectedReal.data(), expectedImag.data());

		for(int i = 0; i < n; ++i)
		{
			const auto idx = static_cast<std::size_t>(i);
			EXPECT_NEAR(actualReal[idx], expectedReal[idx], 1e-5f);
			EXPECT_NEAR(actualImag[idx], expectedImag[idx], 1e-5f);
		}
	}
}

TEST(FrequencyTest, Discrete1dInPlaceAndZero)
{
	float sentinel = 42.0f;
	EXPECT_TRUE(oqmc_frequency_discrete_1d(0, &sentinel, &sentinel, &sentinel,
	                                       &sentinel));
	EXPECT_EQ(sentinel, 42.0f);

	constexpr int sizes[] = {1, 2, 3, 4, 5, 8, 15, 16, 19};
	for(int n : sizes)
	{
		const auto nSize = static_cast<std::size_t>(n);
		std::vector<float> realBuf(nSize);
		std::vector<float> imagBuf(nSize);
		for(int i = 0; i < n; ++i)
		{
			realBuf[static_cast<std::size_t>(i)] =
			    deterministicFloat(static_cast<std::uint32_t>(500 + i));
			imagBuf[static_cast<std::size_t>(i)] =
			    deterministicFloat(static_cast<std::uint32_t>(600 + i));
		}

		std::vector<float> expectedReal(nSize);
		std::vector<float> expectedImag(nSize);
		referenceDiscrete1d(n, realBuf.data(), imagBuf.data(),
		                    expectedReal.data(), expectedImag.data());

		EXPECT_TRUE(oqmc_frequency_discrete_1d(
		    n, realBuf.data(), imagBuf.data(), realBuf.data(), imagBuf.data()));

		for(int i = 0; i < n; ++i)
		{
			const auto idx = static_cast<std::size_t>(i);
			EXPECT_NEAR(realBuf[idx], expectedReal[idx], 1e-5f);
			EXPECT_NEAR(imagBuf[idx], expectedImag[idx], 1e-5f);
		}
	}
}

TEST(FrequencyTest, Discrete2dParity)
{
	constexpr int sizes[] = {4, 5, 8, 12, 16, 17, 24, 32, 33, 64};

	for(int n : sizes)
	{
		const auto npixels = static_cast<std::size_t>(n) * n;
		std::vector<float> in(npixels);
		for(std::size_t i = 0; i < npixels; ++i)
		{
			in[i] =
			    deterministicFloat(static_cast<std::uint32_t>(n * 10000 + i));
		}

		std::vector<float> actual(npixels);
		std::vector<float> expected(npixels);

		EXPECT_TRUE(oqmc_frequency_discrete_2d(n, in.data(), actual.data()));
		referenceDiscrete2d(n, in.data(), expected.data());

		for(std::size_t i = 0; i < npixels; ++i)
		{
			EXPECT_NEAR(actual[i], expected[i], 2e-4f);
		}
	}
}

TEST(FrequencyTest, Discrete3dParity)
{
	float sentinel = 9.0f;
	EXPECT_TRUE(oqmc_frequency_discrete_3d(0, 2, &sentinel, &sentinel));
	EXPECT_TRUE(oqmc_frequency_discrete_3d(4, 0, &sentinel, &sentinel));
	EXPECT_EQ(sentinel, 9.0f);

	struct Case
	{
		int resolution;
		int depth;
	};
	constexpr Case cases[] = {{16, 3}, {13, 2}, {21, 4}};

	for(const auto& c : cases)
	{
		const auto sliceSize =
		    static_cast<std::size_t>(c.resolution) * c.resolution;
		const auto totalSize = sliceSize * static_cast<std::size_t>(c.depth);
		std::vector<float> in(totalSize);
		for(std::size_t i = 0; i < totalSize; ++i)
		{
			in[i] = deterministicFloat(
			    static_cast<std::uint32_t>(70000 + c.resolution * 100 + i));
		}

		std::vector<float> actual(totalSize);
		std::vector<float> expected(totalSize);

		EXPECT_TRUE(oqmc_frequency_discrete_3d(c.resolution, c.depth, in.data(),
		                                       actual.data()));
		for(int z = 0; z < c.depth; ++z)
		{
			referenceDiscrete2d(c.resolution, in.data() + z * sliceSize,
			                    expected.data() + z * sliceSize);
		}

		for(std::size_t i = 0; i < totalSize; ++i)
		{
			EXPECT_NEAR(actual[i], expected[i], 2e-4f);
		}
	}
}

TEST(FrequencyTest, ContinuousParity)
{
	float sentinel = 7.0f;
	EXPECT_TRUE(
	    oqmc_frequency_continuous(2, 4, 2, 0, 1, 0, &sentinel, &sentinel));
	EXPECT_EQ(sentinel, 7.0f);

	float emptyOut[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	EXPECT_TRUE(
	    oqmc_frequency_continuous(0, 4, 2, 0, 1, 2, &sentinel, emptyOut));
	for(float v : emptyOut)
	{
		EXPECT_TRUE(std::isnan(v));
	}
	EXPECT_TRUE(
	    oqmc_frequency_continuous(2, 0, 2, 0, 1, 2, &sentinel, emptyOut));
	for(float v : emptyOut)
	{
		EXPECT_TRUE(std::isnan(v));
	}

	struct Case
	{
		int nsequences;
		int nsamples;
		int ndims;
		int depthA;
		int depthB;
		int resolution;
	};

	constexpr Case cases[] = {
	    {1, 16, 2, 0, 1, 16}, {1, 20, 2, 0, 1, 17},  {2, 8, 2, 0, 1, 1},
	    {2, 8, 2, 0, 1, 2},   {2, 12, 2, 0, 1, 3},   {3, 16, 2, 0, 1, 4},
	    {3, 16, 2, 0, 1, 5},  {4, 32, 4, 1, 3, 15},  {4, 32, 4, 2, 0, 16},
	    {2, 24, 2, 0, 1, 17}, {8, 300, 2, 0, 1, 18}, {3, 64, 2, 0, 1, 32},
	};

	for(const auto& c : cases)
	{
		const auto inCount =
		    static_cast<std::size_t>(c.nsequences) * c.nsamples * c.ndims;
		std::vector<float> in(inCount);
		for(std::size_t i = 0; i < inCount; ++i)
		{
			in[i] = deterministicFloat(
			    static_cast<std::uint32_t>(c.resolution * 100000 + i));
		}

		const auto outCount =
		    static_cast<std::size_t>(c.resolution) * c.resolution;
		std::vector<float> actual(outCount, -1.0f);
		std::vector<float> expected(outCount, -2.0f);

		EXPECT_TRUE(oqmc_frequency_continuous(c.nsequences, c.nsamples, c.ndims,
		                                      c.depthA, c.depthB, c.resolution,
		                                      in.data(), actual.data()));
		referenceContinuous(c.nsequences, c.nsamples, c.ndims, c.depthA,
		                    c.depthB, c.resolution, in.data(), expected.data());

		for(std::size_t i = 0; i < outCount; ++i)
		{
			EXPECT_NEAR(actual[i], expected[i], 2e-4f);
		}
	}
}

} // namespace
