// RUN: ptoas --pto-arch=a5 --pto-backend=vpto --vpto-emit-hivm-llvm %s -o - 2>/dev/null | FileCheck %s

// CHECK-LABEL: define void @get_rls_buf()
// CHECK: call void @llvm.hivm.GET.BUF(i64 [[PIPE:[0-9]+]], i64 0, i64 0)
// CHECK: call void @llvm.hivm.RLS.BUF(i64 [[PIPE]], i64 0, i64 0)

// CHECK-LABEL: define void @copy_ubuf_to_ubuf(
// CHECK: call void @llvm.hivm.MOV.UB.TO.UB.ALIGN.V2.DV(

// CHECK-LABEL: define { <256 x i1>, <256 x i1> } @ppack_punpack(
// CHECK: call <256 x i1> @llvm.hivm.ppack(<256 x i1> %{{.+}}, i32 0)
// CHECK: call <256 x i1> @llvm.hivm.punpack(<256 x i1> %{{.+}}, i32 0)

// CHECK-LABEL: define { <64 x float>, <64 x float> } @part_selects(
// CHECK: call <64 x float> @llvm.hivm.vintlvv2.v64f32(<64 x float> %{{.+}}, <64 x float> %{{.+}}, i32 0)
// CHECK: call <64 x float> @llvm.hivm.vdintlvv2.v64f32(<64 x float> %{{.+}}, <64 x float> %{{.+}}, i32 1)

module {
  func.func @get_rls_buf() attributes {pto.version_selection_applied} {
    pto.get_buf[#pto.pipe_event_type<TLOAD>, 0]
    pto.rls_buf[#pto.pipe_event_type<TLOAD>, 0]
    return
  }

  func.func @copy_ubuf_to_ubuf(%src: !pto.ptr<f32, ub>, %dst: !pto.ptr<f32, ub>) attributes {pto.version_selection_applied} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    pto.copy_ubuf_to_ubuf %src, %dst, %c0, %c1, %c16, %c16, %c16
        : !pto.ptr<f32, ub>, !pto.ptr<f32, ub>, i64, i64, i64, i64, i64
    return
  }

  func.func @ppack_punpack(%mask: !pto.mask) -> (!pto.mask, !pto.mask) attributes {pto.version_selection_applied} {
    %0 = pto.ppack %mask, "LOWER" : !pto.mask -> !pto.mask
    %1 = pto.punpack %mask, "LOWER" : !pto.mask -> !pto.mask
    return %0, %1 : !pto.mask, !pto.mask
  }

  func.func @part_selects(%src0: !llvm.ptr<6>, %src1: !llvm.ptr<6>) -> (!pto.vreg<64xf32>, !pto.vreg<64xf32>) attributes {pto.version_selection_applied} {
    %c0 = arith.constant 0 : index
    %v0 = pto.vlds %src0[%c0] : !llvm.ptr<6> -> !pto.vreg<64xf32>
    %v1 = pto.vlds %src1[%c0] : !llvm.ptr<6> -> !pto.vreg<64xf32>
    %a = pto.vintlvv2 %v0, %v1, "LOWER" : !pto.vreg<64xf32>, !pto.vreg<64xf32> -> !pto.vreg<64xf32>
    %b = pto.vdintlvv2 %v0, %v1, "HIGHER" : !pto.vreg<64xf32>, !pto.vreg<64xf32> -> !pto.vreg<64xf32>
    return %a, %b : !pto.vreg<64xf32>, !pto.vreg<64xf32>
  }
}
