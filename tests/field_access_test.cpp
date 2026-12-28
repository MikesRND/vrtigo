#include <array>

#include <cstdint>
#include <gtest/gtest.h>
#include <vrtigo.hpp>

using namespace vrtigo;
using namespace vrtigo::field;

// =============================================================================
// Basic Field Access API Tests
// Tests for operator[], and make_field_proxy_unchecked() functions
// Detailed FieldProxy tests are in tests/cif/proxy_test.cpp
// =============================================================================

class FieldAccessTest : public ::testing::Test {
protected:
    // Test packet with multiple fields using the field-based API
    // Note: Context packets always have Stream ID per VITA 49.2 spec
    using TestPacket = typed::ContextPacketBuilder<NoTimestamp,                   // TimestampType
                                                   NoClassId,                     // ClassIdType
                                                   bandwidth, sample_rate, gain>; // Fields

    void SetUp() override {
        packet[bandwidth].set_value(1'000'000.0);   // 1 MHz
        packet[sample_rate].set_value(2'000'000.0); // 2 MSPS
        packet[gain].set_encoded(42U);              // Gain has no interpreted support
    }

    alignas(4) std::array<uint8_t, TestPacket::size_bytes()> buffer{};
    TestPacket packet{buffer};
};

TEST_F(FieldAccessTest, SubscriptReturnsProxyWithValues) {
    auto bw = packet[bandwidth];
    ASSERT_TRUE(bw.has_value()) << "Bandwidth should be present";
    EXPECT_EQ(bw.value(), 1'000'000.0);

    auto sr = packet[sample_rate];
    ASSERT_TRUE(sr.has_value()) << "Sample rate should be present";
    EXPECT_EQ(sr.value(), 2'000'000.0);

    auto g = packet[gain];
    ASSERT_TRUE(g.has_value()) << "Gain should be present";
    EXPECT_EQ(g.encoded(), 42U);
}

TEST_F(FieldAccessTest, SubscriptPresenceCheck) {
    EXPECT_TRUE(packet[bandwidth]);
    EXPECT_TRUE(packet[sample_rate]);
    EXPECT_TRUE(packet[gain]);
    EXPECT_FALSE(packet[temperature]);
}

TEST_F(FieldAccessTest, SubscriptWithMissingField) {
    auto temp = packet[temperature];
    EXPECT_FALSE(temp.has_value()) << "Temperature should not be present";
}

TEST_F(FieldAccessTest, UncheckedAccessReturnsRawValue) {
    // make_field_proxy_unchecked() is for compile-time packets only and returns
    // raw values (Q44.20 for bandwidth)
    uint64_t bw_direct = make_field_proxy_unchecked(packet, bandwidth);
    // 1 MHz in Q44.20 format = 1'000'000 * 1'048'576
    EXPECT_EQ(bw_direct, 1'000'000ULL << 20);
}
