#pragma once
// One page stream for short contexts. Above the boundary every request
// uses the same five interleaved page streams regardless of its companions.
constexpr int SplitAt = 4096;
constexpr int PageStreams = 5;
