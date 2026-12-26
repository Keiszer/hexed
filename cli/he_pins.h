/* Checksums of the reference Qwen3-1.7B-Q4_0 inputs. */
#define HE_PIN_GGUF "c876f159707a4e4f70e045106c69db15bfc935a4981706fd4f65c6e7ea1e81c5"
#define HE_PIN_BLOBS "122d1c399b32891eacd1d520242e2ec00f32bb9575b68df374761e9d7089baba"
#define HE_PIN_A1ACT "1c52244e8b6d6230bce1c9cae4114f65a8badb30dc6c635c0280e9324d8e7373"
#ifdef SC3_M6_KV_Q8
static const char *const he_plan_pins[][2] = {{"session_plan.tsv", "fe15a23c033ee3a776baf0b7875133a578f4a9887e0901b05ee3cdaa8cbbf1ff"}, {"header.bin", "b6d37c1463a313b0281af1f6a7b0f58ab43e4ea9f8140f3a7f26ce1702f77d0b"}, {"kv_table.bin", "5805197c46b9b81493778a98500010d47337fb11940a996359cf3a75c25a28cc"}, {"trig.bin", "d24df095f872a74d6456b1d645162ba048978954809e03f2ba891c40827d217d"}, {"rowcache.bin", "e2ade81a917d1ecf1920d05f8e53ff122ec28b7d8ad9ac8fec28ff272a37787e"}};
#else
static const char *const he_plan_pins[][2] = {{"session_plan.tsv", "1c80f4b5293d199072b89de310e55bfdb34ee0373f866e53151eb6378b16c9a6"}, {"header.bin", "3d46b56171cb41ca8bb65b7951a65030fc71baca89a28f0d98b4931194bf086b"}, {"kv_table.bin", "28d8342c9c1beba46180479ca0c7e7c0a6ee37975bdc3983387af74b1103ad69"}, {"trig.bin", "d24df095f872a74d6456b1d645162ba048978954809e03f2ba891c40827d217d"}, {"rowcache.bin", "e2ade81a917d1ecf1920d05f8e53ff122ec28b7d8ad9ac8fec28ff272a37787e"}};
#endif
