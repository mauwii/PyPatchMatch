#pragma once

#include <opencv2/core.hpp>

#include "masked_image.h"
#include "nnf.h"

// A split vote: the weighted low frequencies and their weight, the detail of the best vote and its weight,
// and the weighted texture of the source pixels.
inline constexpr int kSplitChannels = 9;

// The votes for the pixels of some rows of an image: the weighted colors and their weight, or split votes.
class Votes
{
public:
    Votes(const cv::Range &rows, int width, int channels)
        : m_rows(rows), m_sums(rows.size(), width, CV_64FC(channels), cv::Scalar::all(0)),
          m_split(channels == kSplitChannels)
    {
    }
    const cv::Range &rows() const
    {
        return m_rows;
    }
    bool split() const
    {
        return m_split;
    }
    double *at(int y, int x)
    {
        return m_sums.ptr<double>(y - m_rows.start, x);
    }
    const double *at(int y, int x) const
    {
        return m_sums.ptr<double>(y - m_rows.start, x);
    }

private:
    cv::Range m_rows;
    cv::Mat m_sums;
    bool m_split;
};

// The known texture, and in the holes twice the mean texture of the pixels that the split votes came from:
// the distances charge a deficit below half of it, so a fill expects the full texture of its sources.
cv::Mat voted_texture(const MaskedImage &source, const Votes &vote);

// How an EM iteration votes: for the next finer level, with the best vote only, keeping the known pixels, and with
// patches of patch_size.
struct VoteSettings
{
    bool upscaled;
    bool best_only;
    bool keep_known;
    int patch_size;
};

// Expectation step: casts the votes of a field into vote.
void cast_votes(
    const NearestNeighborField &nnf, bool source2target, Votes &vote, const MaskedImage &source,
    const VoteSettings &settings);

// Maximization step: the holes of target, and the known pixels unless keep_known, take their votes.
void maximize_votes(MaskedImage &target, const Votes &vote, const MaskedImage &source, bool keep_known);
