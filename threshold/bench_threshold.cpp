#include "openfhe.h"
#include <chrono>
#include <vector>
#include <unordered_map>
#include <cstdio>
#include <string>

using namespace lbcrypto;
using clk = std::chrono::high_resolution_clock;
static double msec(const clk::time_point& t) {
    return std::chrono::duration<double, std::milli>(clk::now() - t).count();
}

int main(int argc, char** argv) {
    uint32_t n     = (argc > 1) ? std::stoul(argv[1]) : 7;
    uint32_t reps  = (argc > 2) ? std::stoul(argv[2]) : 5;
    uint32_t ring  = (argc > 3) ? std::stoul(argv[3]) : 32768;
    uint32_t thr   = n / 2 + 1;

    CCParams<CryptoContextCKKSRNS> p;
    p.SetMultiplicativeDepth(1);
    p.SetScalingModSize(50);
    p.SetRingDim(ring);
    p.SetBatchSize(8);
    auto cc = GenCryptoContext(p);
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(MULTIPARTY);

    std::vector<KeyPair<DCRTPoly>> kp;
    kp.push_back(cc->KeyGen());
    for (uint32_t i = 1; i < n; i++)
        kp.push_back(cc->MultipartyKeyGen(kp.back().publicKey));
    auto jointPub = kp.back().publicKey;

    auto shares1 = cc->ShareKeys(kp[0].secretKey, n, thr, 1, "shamir");

    std::vector<double> v(8, 0.37);
    auto pt = cc->MakeCKKSPackedPlaintext(v);
    auto ct = cc->Encrypt(jointPub, pt);

    double share_sum = 0, fusion_sum = 0;
    long share_cnt = 0;
    for (uint32_t r = 0; r < reps; r++) {
        std::vector<Ciphertext<DCRTPoly>> parts;
        auto t = clk::now();
        auto lead = cc->MultipartyDecryptLead({ct}, kp[0].secretKey);
        share_sum += msec(t); share_cnt++;
        parts.push_back(lead[0]);
        for (uint32_t i = 1; i < n; i++) {
            t = clk::now();
            auto m = cc->MultipartyDecryptMain({ct}, kp[i].secretKey);
            share_sum += msec(t); share_cnt++;
            parts.push_back(m[0]);
        }
        Plaintext out;
        t = clk::now();
        cc->MultipartyDecryptFusion(parts, &out);
        fusion_sum += msec(t);
        out->SetLength(1);
    }

    std::unordered_map<uint32_t, DCRTPoly> subset;
    uint32_t c = 0;
    for (auto& kv : shares1) { if (c++ < thr) subset[kv.first] = kv.second; }

    double rec_sum = 0, tau_share_sum = 0;
    long tau_cnt = 0;
    for (uint32_t r = 0; r < reps; r++) {
        PrivateKey<DCRTPoly> rec = std::make_shared<PrivateKeyImpl<DCRTPoly>>(cc);
        auto t = clk::now();
        cc->RecoverSharedKey(rec, subset, n, thr, "shamir");
        rec_sum += msec(t);
        t = clk::now();
        auto lead = cc->MultipartyDecryptLead({ct}, rec);
        tau_share_sum += msec(t); tau_cnt++;
    }

    printf("n=%u thresh=%u ring=%u reps=%u\n", n, thr, ring, reps);
    printf("  n-out-of-n : per-share %.3f ms (count=%ld), fusion %.3f ms\n",
           share_sum / share_cnt, share_cnt, fusion_sum / reps);
    printf("  tau-out-of-n: recovered per-share %.3f ms, RecoverSharedKey %.3f ms\n",
           tau_share_sum / tau_cnt, rec_sum / reps);
    return 0;
}
