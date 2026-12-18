import unittest

from qwen4.comprehensive_plan import (SUITES, plan, contexts, matrix, structural, schedule,
                                       planned_runs, recommendations)
from qwen4.device_policy import hardware_policy, settings_for_device
from qwen4.loader_settings import validate_settings
from qwen4.memory import GIB
from qwen4.convert_w3a8 import fallback_modes, grouped_config, estimate_plan, validate_bank
from qwen4.benchmark_node import benchmark_plan

class ComprehensiveTests(unittest.TestCase):
    def test_fixed_plan(self):
        jobs=plan("native")
        self.assertEqual([j["suite"] for j in jobs],list(SUITES))
        self.assertEqual(jobs[5]["allocator"],"cudaMallocAsync")
        self.assertEqual(benchmark_plan("comprehensive","native",999,5,999),jobs)
        self.assertGreater(sum(planned_runs(j,42) for j in jobs),80)
        for job in jobs:
            if job["suite"]=="complete_quantization":
                continue
            s=job["suite"]
            base=structural(settings_for_device(hardware_policy((8,9),24*GIB,
                          {"text_weights_bytes":16*GIB,"mtp_bytes":GIB},True)),s)
            entries=list(schedule(s,job["repeats"],42))
            self.assertEqual(planned_runs(job,42),len(contexts(s))*len(entries))
            for _,cfg,_,_ in entries:
                validate_settings(**{**base,**cfg})

    def test_device_policy(self):
        info={"text_weights_bytes":16*GIB,"mtp_bytes":GIB}
        small=hardware_policy((7,5),8*GIB,info,True)
        large=hardware_policy((12,0),32*GIB,info,True)
        self.assertEqual(small["compute_dtype"],"float16")
        self.assertFalse(small["graph_candidate"])
        self.assertLess(small["expert_page_size"],large["expert_page_size"])
        self.assertTrue(large["fast_mtp_candidate"])
        self.assertFalse(hardware_policy((8,9),32*GIB,info,False)["graph_candidate"])

    def test_uniform_formats(self):
        for bits in (5,6):
            rec=(None,0,"bank",{"shape":[2,64,256],"data_offsets":[0,65536]},f"expert-w{bits}a8")
            estimate=estimate_plan([rec])
            self.assertEqual(estimate["estimated_bytes"],2*64*(256*bits//8+16+4))
            header={"q":{"shape":[2,64,256*bits//8]},"r":{"shape":[2,64,16]},"s":{"shape":[2,64]}}
            group={"expert_indices":[0,1],"precision":f"w{bits}a8","config":dict(grouped_config(bits),num_experts=2),
                   "tensors":{"packed":"q","weight_s_rel":"r","weight_s_channel":"s"}}
            record={"original_shape":[2,64,256],"original_dtype":"BF16","groups":[group]}
            validate_bank(record,header)
            group["tensors"]["weight_codebook"]="invalid"
            with self.assertRaises(ValueError):
                validate_bank(record,header)
        self.assertEqual([m for m,_ in fallback_modes("expert-w3a8",20,True)],["w3a8","w4a8","w5a8","w6a8","int8"])

    def test_rank_does_not_reward_speculation_fallback(self):
        def row(case,mtp,rate):
            return dict(status="ok",case=case,context="short",phase="measured",
                        prompt_sha256="a",generated_tokens=128,settings={"mtp_override":mtp},
                        wall_tokens_per_second=rate,exact_match_to_first_measured_case=True)
        r=recommendations([dict(suite="complete_speculation",allocator="native",status="ok",
            result={"runs":[row("ordinary","off",5),row("fallback","block4",50)]})])
        names=[c["case"] for g in r["ranked_candidates"] for c in g["candidates"]]
        self.assertEqual(names,["ordinary"])

if __name__=="__main__":
    unittest.main()
