#include <stdio.h>
void *memalign(size_t, size_t);
#include <hexagon_sim_timer.h>
typedef int AEEResult; typedef uint64_t remote_handle64;
#define AEE_SUCCESS 0
#define AEE_EBADPARM 14
#define AEE_ENOMEMORY 2
#define TRUE 1
#define FALSE 0
static uint8_t *sim_buf; static uint8_t sim_vtcm[8388608] __attribute__((aligned(65536)));
#define FARF(...)
typedef struct { int type, apptype; struct { int set_dcvs_enable,dcvs_enable,set_bus_params,set_core_params,set_sleep_disable,sleep_disable,dcvs_option,set_dcvs_option; struct { int min_corner,max_corner,target_corner; } bus_params, core_params; } dcvs_v3; struct { int power_up; } hvx; struct { int set_power,power_up,set_clock,target_corner,min_corner,max_corner,perf_mode; } hmx_v2; } HAP_power_request_t;
enum { HAP_power_set_apptype, HAP_POWER_COMPUTE_CLIENT_CLASS, HAP_power_set_DCVS_v3, HAP_power_set_HVX, HAP_power_set_HMX_v2, HAP_DCVS_EXP_VCORNER_MAX, HAP_DCVS_VCORNER_MAX, HAP_DCVS_V2_PERFORMANCE_MODE, HAP_CLK_PERF_HIGH };
#define HAP_power_set(a,b) ((void)(b),0)
typedef struct { int x; } compute_res_vtcm_page_t; typedef struct { int x; } compute_res_attr_t;
#define HAP_compute_res_query_VTCM(a,t,b,c,d) (*(t)=8388608)
#define HAP_compute_res_attr_init(a) (void)(a)
#define HAP_compute_res_attr_set_serialize(a,b) (void)0
#define HAP_compute_res_attr_set_cache_mode(a,b) (void)0
#define HAP_compute_res_attr_set_vtcm_param_v2(a,b,c,d) (void)0
#define HAP_compute_res_attr_set_hmx_param(a,b) (void)0
#define HAP_compute_res_attr_set_release_callback(a,b,c) (void)0
#define HAP_compute_res_acquire(a,b) 1
#define HAP_compute_res_attr_get_vtcm_ptr_v2(a,p,n) (*(p)=sim_vtcm,*(n)=8388608,0)
#define HAP_compute_res_acquire_cached(a,b) 0
#define HAP_compute_res_release(a) (void)0
#define HAP_compute_res_release_cached(a) (void)0
#define HAP_PROT_READ 1
#define HAP_PROT_WRITE 2
#define HAP_mmap2(a,b,c,d,e,f) ((void*)sim_buf)
#define HAP_munmap2(a,b) (void)0
typedef int qurt_thread_t; typedef struct { int x; } qurt_thread_attr_t; typedef uint32_t qurt_addr_t;
#define qurt_thread_attr_init(a) (void)(a)
#define qurt_thread_attr_set_stack_addr(a,b) (void)0
#define qurt_thread_attr_set_stack_size(a,b) (void)0
#define qurt_thread_attr_set_priority(a,b) (void)0
#define qurt_thread_attr_set_name(a,b) (void)0
static int sim_create(int*t,void(*f)(void*),void*a){ *t=1; f(a); return 0; }
#define qurt_thread_create(t,a,f,p) sim_create(t,f,(void*)(p))
#define qurt_thread_join(t,s) (*(s)=0)
#define qurt_thread_get_id() 1
#define qurt_thread_get_priority(x) 100
#define QURT_HVX_MODE_128B 1
#define qurt_hvx_lock(x) 0
#define qurt_hvx_unlock() (void)0
#define qurt_timer_get_ticks() hexagon_sim_read_pcycles()
#define QURT_TIMER_TIMETICK_TO_US(x) ((x)/1000ull)
#define QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL 0
#define QURT_MEM_DCACHE 0
#define qurt_mem_cache_clean(...) (void)0
