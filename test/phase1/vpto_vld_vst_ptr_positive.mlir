// RUN: ptoas --pto-backend=vpto %s -o - | FileCheck %s

// CHECK-LABEL: @vld_vst_ptr_positive
// CHECK: %[[MASK_ALL:.+]] = pto.pset_b32 "PAT_ALL" : !pto.mask
// CHECK: %[[ALIGN:.+]] = pto.vldas %{{.+}}[%{{.+}}] : !llvm.ptr<6> -> !pto.align
// CHECK: %[[V0:.+]] = pto.vlds %{{.+}} : !llvm.ptr<6> -> !pto.vreg<64xf32>
// CHECK: %[[V1:.+]], %[[ALIGN2:.+]], %[[SRC2:.+]] = pto.vldus %{{.+}}[%{{.+}}], %[[ALIGN]] : !llvm.ptr<6>, !pto.align -> !pto.vreg<64xf32>, !pto.align, !llvm.ptr<6>
// CHECK: %[[PMASK:.+]] = pto.plds %{{.+}} : !llvm.ptr<6> -> !pto.mask
// CHECK: pto.vsts %[[V0]], %{{.+}}, %[[MASK_ALL]] : !pto.vreg<64xf32>, !llvm.ptr<6>, !pto.mask
// CHECK: pto.vsts %[[V1]], %{{.+}}, %[[PMASK]] : !pto.vreg<64xf32>, !llvm.ptr<6>, !pto.mask
// CHECK: pto.psts %[[MASK_ALL]], %{{.+}} : !pto.mask, !llvm.ptr<6>
module {
  func.func @vld_vst_ptr_positive(%src: !llvm.ptr<6>, %dst: !llvm.ptr<6>,
                                  %index: index) {
    %mask_all = pto.pset_b32 "PAT_ALL" : !pto.mask
    %align = pto.vldas %src[%index] : !llvm.ptr<6> -> !pto.align
    %v0 = pto.vlds %src[%index] : !llvm.ptr<6> -> !pto.vreg<64xf32>
    %v1, %align2, %src2 = pto.vldus %src[%index], %align : !llvm.ptr<6>, !pto.align -> !pto.vreg<64xf32>, !pto.align, !llvm.ptr<6>
    %pmask = pto.plds %src[%index] : !llvm.ptr<6> -> !pto.mask
    pto.vsts %v0, %dst[%index], %mask_all : !pto.vreg<64xf32>, !llvm.ptr<6>, !pto.mask
    pto.vsts %v1, %dst[%index], %pmask : !pto.vreg<64xf32>, !llvm.ptr<6>, !pto.mask
    pto.psts %mask_all, %dst[%index] : !pto.mask, !llvm.ptr<6>
    return
  }
}
