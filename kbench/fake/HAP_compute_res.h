#include "fake.h"
typedef struct { unsigned v; } compute_res_attr_t; typedef struct { int x; } compute_res_vtcm_page_t;
#define HAP_compute_res_query_VTCM(a, t, l1, av, l2) (*(t) = 8388608u, (void)(l1), (void)(l2), *(av) = *(t), 0)
#define HAP_compute_res_attr_init(a) ((a)->v = 0)
#define HAP_compute_res_attr_set_serialize(a, b) ((void)0)
#define HAP_compute_res_attr_set_cache_mode(a, b) ((void)0)
#define HAP_compute_res_attr_set_vtcm_param_v2(a, x, y, z) ((a)->v = (x))
#define HAP_compute_res_attr_set_hmx_param(a, b) ((void)0)
#define HAP_compute_res_attr_set_release_callback(a, f, p) ((void)(f))
extern uint8_t fk_vtcm[]; extern int fk_held;
#define HAP_compute_res_acquire(a, t) (fk_held++, 7u)
#define HAP_compute_res_attr_get_vtcm_ptr_v2(a, p, n) (*(p) = fk_vtcm, *(n) = (a)->v, 0)
#define HAP_compute_res_acquire_cached(c, t) (fk_held++, 0)
#define HAP_compute_res_release_cached(c) (fk_held--)
#define HAP_compute_res_release(c) (fk_held--)
