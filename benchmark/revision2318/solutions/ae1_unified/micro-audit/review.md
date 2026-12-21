# Independent micro-audit source review
Engine: in-process Codex fallback；仅审冻结source-manifest及三份源/脚本；未编译、未运行GPU，runtime N=0，未触及原actor或产品/AE1 driver。
结论：APPROVE（源级），未发现新增major/blocker；实际编译/正确性拒绝试验/92格结果仍由根验证，不把本审查当运行通过。
原main至全部eventDestroy的字节在仅移除observed_hits数组及count后host保存后完全一致，原GPU audit逐字节一致；请求、预填、8loop、3warm+5event均未改，新增copy/for_each/CPU检查在audited-lookup.cu:275之后。
独立参考来自只读期间实际resident keys的for_each遍历而非find flags/计数；snapshot写入受post容量保护并有overflow/count、排序unique及原插入键域检查（:106–118、:283–303），不循环自证。
末次全部B行mask及B×D个FP32 bit含原zero-miss逐项核对；所有8次hitcount和LAST分别对独立membership/last-key交集核对（:304–328）；不声称每次均独立复制了完整mask。
25% target严格要求rows=capacity/4、pre=rows−B、post=rows、LAST=B及全部FIND=B；固定真cuco fig3未改，故原GPU逐hit完整值/索引检查在此闭合为全B行（measure.sh:94–115）。
75%允许合法淘汰，按独立真实resident集合给期望；只要求配对HKV基数一致，不要求留存键集合一致，未以全命中替换该场景（:116–132、:150–152）。
纯AST构造核对92个唯一cell=72 regression+20 target；几何/seed/mode/轮转、META实际激活、source/ELF、每进程实际UUID、5次event非独立N、timeout/失败保留与拒绝门均在（measure.sh:44–67、:82–161）。
编译/输出使用perf-audited和新results目录，不覆盖原ELF；build/measure均核对原lookup、固定fig3、输入头清单和新audit source；source tag与POST_AUDIT绑定，失败不产排名或重用旧结果。
独立静态核对：normalized prefix及GPU audit哈希与manifest匹配，原lookup/fig3本地冻结副本哈希一致，三份新源/脚本逐一匹配manifest；无GPU观察或性能结论。
audited-lookup.cu SHA256：317262adedbdf006afc1dfa760ac5bddc9555fe3c8149e936afa28e29be728f0
build.sh SHA256：7a8a7aaea1299fe7bc39dee5afad6ead6952efcaf4cb7ac2ddf78bdeddb52484
measure.sh SHA256：36d2cb3fa10d342d31785df8d38a9d5422869ad7ed99e3ec3f25777f263d087c
source-manifest.json SHA256：5f09993fa0e9f5db6417e203c4d9009999b578867cb92965d6ce0371e0e11ae5；VERDICT_MARKER: APPROVE（source only）。
