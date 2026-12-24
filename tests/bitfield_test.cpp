// Tests for the internal bitfield API (vrtigo::detail)
#include "vrtigo/detail/bitfield.hpp"

#include <array>
#include <span>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>

using namespace vrtigo::detail;

TEST(BitFieldTest, BasicFieldOperations) {
    using TestField1 = BitField<uint32_t, 0, 8>;   // bits 7-0
    using TestField2 = BitField<uint32_t, 8, 8>;   // bits 15-8
    using TestField3 = BitField<uint32_t, 16, 16>; // bits 31-16
    using TestLayout = BitFieldLayout<TestField1, TestField2, TestField3>;

    std::array<std::byte, 4> buffer{};
    BitFieldAccessor<TestLayout, false> accessor(buffer); // Host byte order (no swap)

    accessor.set<TestField1>(0x12);
    accessor.set<TestField2>(0x34);
    accessor.set<TestField3>(0x5678);

    EXPECT_EQ(accessor.get<TestField1>(), 0x12U);
    EXPECT_EQ(accessor.get<TestField2>(), 0x34U);
    EXPECT_EQ(accessor.get<TestField3>(), 0x5678U);

    // Without byte swapping, the buffer holds the word in host order
    uint32_t raw_value;
    std::memcpy(&raw_value, buffer.data(), sizeof(raw_value));
    EXPECT_EQ(raw_value, 0x56783412U);
}

TEST(BitFieldTest, SingleBitFlags) {
    using Flag0 = BitFlag<0>;
    using Flag7 = BitFlag<7>;
    using Flag15 = BitFlag<15>;
    using Flag31 = BitFlag<31>;
    using FlagLayout = BitFieldLayout<Flag0, Flag7, Flag15, Flag31>;

    std::array<std::byte, 4> flag_buffer{};
    BitFieldAccessor<FlagLayout, false> accessor(flag_buffer);

    accessor.set<Flag0>(true);
    accessor.set<Flag7>(true);
    accessor.set<Flag31>(true);

    EXPECT_TRUE(accessor.get<Flag0>());
    EXPECT_TRUE(accessor.get<Flag7>());
    EXPECT_FALSE(accessor.get<Flag15>());
    EXPECT_TRUE(accessor.get<Flag31>());

    uint32_t raw_flags;
    std::memcpy(&raw_flags, flag_buffer.data(), sizeof(raw_flags));
    EXPECT_EQ(raw_flags, 0x80000081U);
}

TEST(BitFieldTest, MultiWordLayout) {
    // Define a 4-word structure similar to VRT header
    // Word 0: Header fields
    using PacketType = BitField<uint32_t, 28, 4, 0>;  // Word 0, bits 31-28
    using HasStreamId = BitField<uint32_t, 27, 1, 0>; // Word 0, bit 27
    using HasClassId = BitField<uint32_t, 26, 1, 0>;  // Word 0, bit 26
    using PacketSize = BitField<uint32_t, 0, 16, 0>;  // Word 0, bits 15-0

    // Word 1: Stream ID
    using StreamId = BitField<uint32_t, 0, 32, 1>; // Word 1, all bits

    // Word 2-3: Class ID (64-bit)
    using ClassOUI = BitField<uint32_t, 8, 24, 2>;  // Word 2, bits 31-8
    using ClassICC = BitField<uint32_t, 16, 16, 3>; // Word 3, bits 31-16
    using ClassPCC = BitField<uint32_t, 0, 16, 3>;  // Word 3, bits 15-0

    using MultiWordLayout = BitFieldLayout<PacketType, HasStreamId, HasClassId, PacketSize,
                                           StreamId, ClassOUI, ClassICC, ClassPCC>;

    // Check that layout correctly calculates 4 words needed
    static_assert(MultiWordLayout::num_words == 4, "Should need 4 words");

    // Create a 16-byte (4-word) buffer
    std::array<std::byte, 16> multi_buffer{};
    BitFieldAccessor<MultiWordLayout, true> multi_accessor(multi_buffer);

    // Set fields in different words
    multi_accessor.set<PacketType>(0x4);      // Word 0
    multi_accessor.set<HasStreamId>(true);    // Word 0
    multi_accessor.set<HasClassId>(true);     // Word 0
    multi_accessor.set<PacketSize>(1234);     // Word 0
    multi_accessor.set<StreamId>(0x12345678); // Word 1
    multi_accessor.set<ClassOUI>(0xABCDEF);   // Word 2
    multi_accessor.set<ClassICC>(0x1234);     // Word 3
    multi_accessor.set<ClassPCC>(0x5678);     // Word 3

    EXPECT_EQ(multi_accessor.get<PacketType>(), 0x4U);
    EXPECT_EQ(multi_accessor.get<HasStreamId>(), 1U);
    EXPECT_EQ(multi_accessor.get<HasClassId>(), 1U);
    EXPECT_EQ(multi_accessor.get<PacketSize>(), 1234U);
    EXPECT_EQ(multi_accessor.get<StreamId>(), 0x12345678U);
    EXPECT_EQ(multi_accessor.get<ClassOUI>(), 0xABCDEFU);
    EXPECT_EQ(multi_accessor.get<ClassICC>(), 0x1234U);
    EXPECT_EQ(multi_accessor.get<ClassPCC>(), 0x5678U);
}

TEST(BitFieldTest, FullWidthFields) {
    // A 64-bit full-width field must not hit an undefined shift
    using FullWidth64_0 = BitField<uint64_t, 0, 64, 0>; // Bytes 0-7
    using FullWidth64_1 = BitField<uint64_t, 0, 64, 2>; // Bytes 8-15 (word 2, not 1!)
    using FullWidthLayout = BitFieldLayout<FullWidth64_0, FullWidth64_1>;

    std::array<std::byte, 16> full_buffer{}; // 2 * 8 bytes
    BitFieldAccessor<FullWidthLayout> full_accessor(full_buffer);

    full_accessor.set<FullWidth64_0>(0x123456789ABCDEF0ULL);
    full_accessor.set<FullWidth64_1>(0xDEADBEEFCAFEBABEULL);

    EXPECT_EQ(full_accessor.get<FullWidth64_0>(), 0x123456789ABCDEF0ULL);
    EXPECT_EQ(full_accessor.get<FullWidth64_1>(), 0xDEADBEEFCAFEBABEULL);

    // Also test 32-bit full-width (different layout)
    using FullWidth32 = BitField<uint32_t, 0, 32, 0>;
    using Layout32 = BitFieldLayout<FullWidth32>;
    std::array<std::byte, 4> buffer32{};
    BitFieldAccessor<Layout32> accessor32(buffer32);
    accessor32.set<FullWidth32>(0xDEADBEEF);
    EXPECT_EQ(accessor32.get<FullWidth32>(), 0xDEADBEEFU);
}

// Runtime validation-as-data (dynamic::DataPacketView style)
TEST(BitFieldTest, RuntimeAccessorValidBuffer) {
    using TestField = BitField<uint32_t, 0, 32, 0>;
    using TestLayout = BitFieldLayout<TestField>;

    // Correct size buffer - operations return valid optionals
    std::array<std::byte, 4> good_buffer{};
    std::span<std::byte> good_span(good_buffer);
    RuntimeBitFieldAccessor<TestLayout> good_accessor(good_span);

    EXPECT_TRUE(good_accessor.is_valid());
    EXPECT_TRUE(good_accessor.valid()); // Alias works too

    good_accessor.set<TestField>(0x12345678);
    auto value = good_accessor.get<TestField>();
    ASSERT_TRUE(value.has_value());
    EXPECT_EQ(*value, 0x12345678U);
}

TEST(BitFieldTest, RuntimeAccessorTooSmallBuffer) {
    using TestField = BitField<uint32_t, 0, 32, 0>;
    using TestLayout = BitFieldLayout<TestField>;

    // Too small buffer - validation state is data, operations return nullopt
    std::array<std::byte, 2> small_buffer{};
    std::span<std::byte> small_span(small_buffer);
    RuntimeBitFieldAccessor<TestLayout> small_accessor(small_span);

    EXPECT_FALSE(small_accessor.is_valid());
    EXPECT_FALSE(small_accessor.valid());

    // get() returns nullopt on invalid buffer (safe, no UB)
    EXPECT_FALSE(small_accessor.get<TestField>().has_value());

    // set() is no-op on invalid buffer (safe, no UB)
    small_accessor.set<TestField>(0xDEADBEEF);
    EXPECT_FALSE(small_accessor.get<TestField>().has_value());
    EXPECT_EQ(small_buffer[0], std::byte{0});
    EXPECT_EQ(small_buffer[1], std::byte{0});
}

TEST(BitFieldTest, RuntimeAccessorGetMultiple) {
    // get_multiple() returns tuple of optionals
    using Field1 = BitField<uint32_t, 0, 16, 0>;
    using Field2 = BitField<uint32_t, 16, 16, 0>;
    using MultiLayout = BitFieldLayout<Field1, Field2>;

    std::array<std::byte, 4> multi_buffer{};
    RuntimeBitFieldAccessor<MultiLayout> multi_accessor(multi_buffer);
    multi_accessor.set<Field1>(0x1234);
    multi_accessor.set<Field2>(0x5678);

    auto [val1, val2] = multi_accessor.get_multiple<Field1, Field2>();
    ASSERT_TRUE(val1.has_value());
    EXPECT_EQ(*val1, 0x1234U);
    ASSERT_TRUE(val2.has_value());
    EXPECT_EQ(*val2, 0x5678U);
}

TEST(BitFieldTest, MixedStorageTypes) {
    // uint64_t field at word 0 spans bytes 0-7 (VRT words 0-1)
    // uint32_t field at word 2 occupies bytes 8-11 (VRT word 2)
    // These don't overlap, so the layout is valid
    using Field64 = BitField<uint64_t, 0, 64, 0>; // Bytes 0-7
    using Field32 = BitField<uint32_t, 0, 32, 2>; // Bytes 8-11
    using MixedLayout = BitFieldLayout<Field64, Field32>;

    static_assert(MixedLayout::word_size == 4, "VRT uses 32-bit words");
    static_assert(MixedLayout::required_bytes == 12, "Need 12 bytes (0-11)");
    static_assert(MixedLayout::num_words == 3, "Need 3 VRT words (ceil(12/4))");

    std::array<std::byte, 12> mixed_buffer{};
    BitFieldAccessor<MixedLayout, true> mixed_accessor(mixed_buffer);

    mixed_accessor.set<Field64>(0x123456789ABCDEF0ULL);
    mixed_accessor.set<Field32>(0xDEADBEEF);

    EXPECT_EQ(mixed_accessor.get<Field64>(), 0x123456789ABCDEF0ULL);
    EXPECT_EQ(mixed_accessor.get<Field32>(), 0xDEADBEEFU);
}

TEST(BitFieldTest, MultiWordSpanningField) {
    // uint64_t at word_index=1 spans bytes 4-11
    // This should require 3 VRT words total (words 0, 1, 2)
    using Field64AtWord1 = BitField<uint64_t, 0, 64, 1>; // Bytes 4-11
    using SpanLayout = BitFieldLayout<Field64AtWord1>;

    static_assert(SpanLayout::required_bytes == 12, "Bytes 0-11 needed");
    static_assert(SpanLayout::num_words == 3, "3 VRT words (0,1,2)");

    std::array<std::byte, 12> span_buffer{};
    BitFieldAccessor<SpanLayout, true> span_accessor(span_buffer);

    span_accessor.set<Field64AtWord1>(0xCAFEBABEDEADBEEFULL);
    EXPECT_EQ(span_accessor.get<Field64AtWord1>(), 0xCAFEBABEDEADBEEFULL);
}

// Compile-time validation (uncomment to test)
/*
{
    // This should fail at compile time - overlapping fields in same word (bit-level)
    using BadField1 = BitField<uint32_t, 0, 8, 0>;
    using BadField2 = BitField<uint32_t, 4, 8, 0>;  // Overlaps with BadField1 in word 0
    using BadLayout = BitFieldLayout<BadField1, BadField2>;
    // Compilation error: "BitField layout contains overlapping fields"
}

{
    // This should fail - overlapping byte ranges (multi-word spanning)
    using Field64 = BitField<uint64_t, 0, 64, 0>;   // Bytes 0-7 (words 0-1)
    using Field32 = BitField<uint32_t, 0, 32, 1>;   // Bytes 4-7 (word 1) - OVERLAPS!
    using BadLayout = BitFieldLayout<Field64, Field32>;
    // Compilation error: "BitField layout contains overlapping fields"
    // uint64_t at word 0 spans bytes 0-7, uint32_t at word 1 spans bytes 4-7
}

{
    // This should be OK - same bit positions but different words, no byte overlap
    using OkField1 = BitField<uint32_t, 0, 8, 0>;   // Word 0, bytes 0-3
    using OkField2 = BitField<uint32_t, 0, 8, 1>;   // Word 1, bytes 4-7 - OK!
    using OkLayout = BitFieldLayout<OkField1, OkField2>;
}
*/
