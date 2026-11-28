
    use super::{Lowered, Numeric, Parts, buffer_format, half_shift, lower};
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;

    #[test]
    fn packed_pixel_inputs_find_their_second_row() {
        use super::super::container::SigElement;
        use super::half_input_partners;
        use crate::native::{PsInput, Usage};
        let entry = |row, row2, pack2| PsInput {
            usage: Usage::Generic,
            row,
            mask: 0xF,
            attr: row,
            flat: false,
            fp16: true,
            pack2,
            row2,
        };
        let element = |row| SigElement {
            name: "TEXCOORD".into(),
            index: row,
            kind: 0,
            comp: 9,
            interp: 2,
            row: Some(row),
            col: 0,
            cols: 4,
            usage: 0,
            half: true,
        };
        // Rows 0 and 3 pack and leave their second row out; 5 names its
        // own (6). Unnamed 16-bit rows: 1, 4, 6, 7.
        let io = StageIo::Ps {
            inputs: vec![entry(0, 0, true), entry(3, 3, true), entry(5, 6, true)],
            input_addr: 0,
            db_shader_control: 0,
            patches: vec![],
        };
        let sig: Vec<_> = [0, 1, 3, 4, 5, 6, 7].map(element).into();
        let p = half_input_partners(&io, &sig);
        assert_eq!(p.get(&0), Some(&1));
        assert_eq!(p.get(&3), Some(&4));
        assert_eq!(p.get(&5), None);
    }

    /// The packed pedestrian layouts of the title: an element
    /// behind another one in its register follows in the first parameter
    /// with a dword left, and is not a half of its register's row.
    #[test]
    fn packed_elements_behind_another_take_the_first_free_dword() {
        use super::super::container::SigElement;
        use super::packed_half;
        let element = |index, row, col, cols| SigElement {
            name: "TEXCOORD".into(),
            index,
            kind: 0,
            comp: 9,
            interp: 2,
            row: Some(row),
            col,
            cols,
            usage: 0,
            half: true,
        };
        // MS_VS_PedTransformPreSkinD_Packed 005fe88ec1bdc0c7 and its pixel
        // shader 93667197d3d05e1c: TEXCOORD6 is one value at register 4
        // column 3; parameter 3 (rows 6 and 7) carries it in dword 3.
        let sig = vec![
            element(1, 2, 0, 4),
            element(2, 3, 0, 4),
            element(4, 4, 0, 3),
            element(6, 4, 3, 1),
            element(3, 5, 0, 4),
            element(5, 6, 0, 4),
            element(7, 7, 0, 2),
            element(9, 9, 0, 3),
            element(11, 10, 0, 3),
            element(15, 12, 0, 4),
        ];
        let packs = [
            (2, Some(3)),
            (4, Some(5)),
            (6, Some(7)),
            (9, Some(10)),
            (12, None),
        ];
        let at = |a, h| packed_half(&sig, &packs, a, h);
        // Parameter 2: TEXCOORD4's three values, a zero half, TEXCOORD3.
        assert_eq!(at(4, 2), Some((4, 2)));
        assert_eq!(at(4, 3), None);
        assert_eq!(at(4, 4), Some((5, 0)));
        assert_eq!(at(4, 7), Some((5, 3)));
        // Parameter 3: TEXCOORD5, TEXCOORD7, then TEXCOORD6 alone.
        assert_eq!(at(6, 3), Some((6, 3)));
        assert_eq!(at(6, 5), Some((7, 1)));
        assert_eq!(at(6, 6), Some((4, 3)));
        assert_eq!(at(6, 7), None);
        // Parameters without such an element are as before.
        assert_eq!(at(9, 3), None);
        assert_eq!(at(9, 4), Some((10, 0)));
        assert_eq!(at(12, 3), Some((12, 3)));
        assert_eq!(at(12, 4), None);
        // The common layout (29805d23a495cdf8): TEXCOORD7 is two values at
        // register 1 columns 2-3; parameter 0 is TEXCOORD0, TEXCOORD1,
        // TEXCOORD7.
        let sig = vec![
            element(0, 1, 0, 2),
            element(7, 1, 2, 2),
            element(1, 2, 0, 4),
            element(2, 3, 0, 4),
            element(4, 4, 0, 3),
        ];
        let packs = [(3, Some(4)), (1, Some(2))];
        let at = |a, h| packed_half(&sig, &packs, a, h);
        assert_eq!(at(1, 1), Some((1, 1)));
        assert_eq!(at(1, 2), Some((2, 0)));
        assert_eq!(at(1, 5), Some((2, 3)));
        assert_eq!(at(1, 6), Some((1, 2)));
        assert_eq!(at(1, 7), Some((1, 3)));
        assert_eq!(at(3, 6), Some((4, 2)));
        assert_eq!(at(3, 7), None);
        // A row no element holds gives nothing, as before.
        assert_eq!(packed_half(&sig, &[(8, None)], 8, 0), None);
    }

    /// Whether a synthetic compute program translates with these input registers.
    fn lowers(words: &[u32], rsrc2: u32) -> Result<(), crate::ShaderError> {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 256,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2,
                threads: [1, 1, 1],
            }),
            code,
        };
        let p = ir::build(&native.code, false, 256).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        })
        .map(|_| ())
    }

    /// Lowers a compute program with the root parameters `layout` (in user
    /// SGPRs from s0 on) and the used resources `used`.
    fn lower_with(
        words: &[u32],
        layout: Vec<RootParam>,
        used: Vec<UsedResource>,
    ) -> Result<Lowered, crate::ShaderError> {
        lower_wave(words, layout, used, false)
    }

    /// [`lower_with`] in wave64 if `wave64`.
    fn lower_wave(
        words: &[u32],
        layout: Vec<RootParam>,
        used: Vec<UsedResource>,
        wave64: bool,
    ) -> Result<Lowered, crate::ShaderError> {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let sgprs: u32 = layout.iter().map(|p| p.sgprs).sum();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64,
            vgprs: 256,
            layout,
            used,
            io: StageIo::Cs(ComputeIo {
                // The layout's user SGPRs (at least two), 512 bytes of LDS.
                rsrc2: 1 << 15 | sgprs.max(2) << 1,
                threads: [1, 1, 1],
            }),
            code,
        };
        let p = ir::build(&native.code, wave64, 256).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
        let io = io::raise(&p, &native).unwrap();
        lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        })
    }

    /// Root parameter `slot` in user SGPRs from `user_data` on.
    fn root(root: RootType, user_data: u8, slot: u8) -> RootParam {
        RootParam {
            root,
            table_offset_dwords: 0,
            sgprs: if root == RootType::Descriptor { 2 } else { 1 },
            base_register: 0,
            user_data,
            slot,
        }
    }

    /// Lowers a one-thread compute program that copies four root constants
    /// (s0..s3) into v1..v4, runs `body`, and stores v0 to a raw buffer from a
    /// descriptor table, so the vector instructions in `body` have an effect.
    fn lowers_valu(body: &[u32]) -> Result<(), crate::ShaderError> {
        let mut words = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0
            0xFA00_0000,
        ];
        // v_mov_b32 v1..v4, s0..s3
        words.extend((0..4u32).map(|i| 0x7E00_0200 | (i + 1) << 17 | i));
        words.extend_from_slice(body);
        words.extend_from_slice(&[
            0xE070_0000, // buffer_store_dword v0, off, s[8:11], 0
            0x8002_0000,
            S_ENDPGM,
        ]);
        let constants = RootParam {
            sgprs: 4,
            ..root(RootType::Constants, 0, 0)
        };
        let buffer = UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        };
        lower_with(
            &words,
            vec![constants, root(RootType::Table, 4, 1)],
            vec![buffer],
        )
        .map(|_| ())
    }

    #[test]
    fn the_24_bit_multiplies_lower_both_halves() {
        // VOP2 `op v0, v1, v2`: v_mul_i32_i24 and v_mul_u32_u24 (the low
        // dword) and v_mul_hi_i32_i24 and v_mul_hi_u32_u24 (the high one).
        for op in [0x09u32, 0x0A, 0x0B, 0x0C] {
            let word = op << 25 | 2 << 9 | 0x101;
            lowers_valu(&[word]).unwrap_or_else(|e| panic!("VOP2 {op:#x}: {e}"));
        }
    }

    #[test]
    fn buffer_cache_invalidations_lower_as_no_ops() {
        // MUBUF opcode 0x071/0x072 with no data operand: the title asks the
        // host to invalidate its cached view of a buffer.
        assert!(lowers(&[0xE1C4_0000, 0, S_ENDPGM], 0).is_ok(), "buffer_gl0_inv");
        assert!(lowers(&[0xE1C8_0000, 0, S_ENDPGM], 0).is_ok(), "buffer_gl1_inv");
    }

    #[test]
    fn sums_of_absolute_differences_lower() {
        // VOP3 `op v0, v1, v2, v3`: v_sad_u8, v_sad_hi_u8, v_sad_u16,
        // v_sad_u32 and v_msad_u8.
        for op in [0x15Au32, 0x15B, 0x15C, 0x15D, 0x171] {
            let words = [0xD400_0000 | op << 16, 0x101 | 0x102 << 9 | 0x103 << 18];
            lowers_valu(&words).unwrap_or_else(|e| panic!("VOP3 {op:#x}: {e}"));
        }
    }

    #[test]
    fn a_scalar_carry_chain_reaches_the_select() {
        // The high dword of a 64-bit add or subtract, then a select on the
        // carry (borrow) the high half leaves in SCC, and a branch on it
        // (only code with an effect needs its operands).
        let add = [
            0xBE80_03C1, // s_mov_b32 s0, -1
            0xBE81_0380, // s_mov_b32 s1, 0
            0x8000_8100, // s_add_u32 s0, s0, 1
            0x8201_8001, // s_addc_u32 s1, s1, 0
            0x8502_0001, // s_cselect_b32 s2, s1, s0
            0xBF07_8002, // s_cmp_lg_u32 s2, 0
            0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
            0xBE83_0380, // s_mov_b32 s3, 0
            S_ENDPGM,
        ];
        let sub = [
            0xBE80_0380, // s_mov_b32 s0, 0
            0xBE81_0380, // s_mov_b32 s1, 0
            0x8080_8100, // s_sub_u32 s0, s0, 1
            0x8281_8001, // s_subb_u32 s1, s1, 0
            0x8502_0001, // s_cselect_b32 s2, s1, s0
            0xBF07_8002, // s_cmp_lg_u32 s2, 0
            0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
            0xBE83_0380, // s_mov_b32 s3, 0
            S_ENDPGM,
        ];

        for words in [add, sub] {
            lowers(&words, 0).unwrap();
        }
    }

    fn perm_features(selector: u32) -> u64 {
        // Synthetic compute shader:
        // v0 is the thread ID and can supply a dynamic selector.
        // Store the result in LDS to keep the permutation live.
        let words = [
            0x7E02_02FFu32,
            0x817F_34AB,
            0x7E04_02FF,
            0xFE01_56CD,
            0xD744_0003,
            257 | (258 << 9) | (selector << 18),
            0x3408_0082,
            0xD834_0000,
            0x0000_0304,
            S_ENDPGM,
        ];

        let code: Vec<u8> = words.iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();

        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 256,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 1 << 15,
                threads: [64, 1, 1],
            }),
            code,
        };

        let p = ir::build(&native.code, false, 256).unwrap();

        assert!(p.blocks.iter()
            .flat_map(|b| &b.insts)
            .any(|i| i.name() == "v_perm_b32"));

        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();

        let io = io::raise(&p, &native).unwrap();

        let emitted = lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        }).unwrap();

        let container =
            crate::Container::parse(&emitted.dxil).unwrap();

        let features =
            container.part(crate::FourCC::SFI0).unwrap();

        u64::from_le_bytes(features.data.try_into().unwrap())
    }

    #[test]
    fn perm_constant_selector_needs_no_int64() {
        assert_eq!(perm_features(128) & 0x8000, 0);
    }

    #[test]
    fn perm_dynamic_selector_needs_no_int64() {
        assert_eq!(
            perm_features(256) & 0x8000,
            0,
            "dynamic v_perm_b32 must not require INT64"
        );
    }

    #[test]
    fn a_descriptor_selected_by_scc_picks_its_heap_index() {
        // Two buffer descriptors loaded from the table at s0, one picked by
        // a root constant (s1) with s_cselect_b64 per half, and loaded
        // through by index and stored to LDS so the load is needed.
        let words = [
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null
            0xF408_0302,
            0xFA00_0010, // s_load_dwordx4 s[12:15], s[4:5], 0x10
            0xBF06_8001, // s_cmp_eq_u32 s1, 0
            0x8590_0C08, // s_cselect_b64 s[16:17], s[8:9], s[12:13]
            0x8592_0E0A, // s_cselect_b64 s[18:19], s[10:11], s[14:15]
            0xE030_2000,
            0x8004_0100, // buffer_load_dword v1, v0, s[16:19], 0 idxen
            0xD834_0000,
            0x0000_0100, // ds_write_b32 v0, v1
            S_ENDPGM,
        ];
        let layout = || vec![root(RootType::Table, 0, 0), root(RootType::Constants, 1, 1)];
        // Both are structured buffers of dwords in the table's range.
        let used = || {
            vec![UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 4,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }]
        };
        lower_with(&words, layout(), used()).unwrap();
    }

    /// Tables of 2D textures at s0 and samplers at s1.
    fn texture_tables() -> (Vec<RootParam>, Vec<UsedResource>) {
        let range = |kind, user_data, slot| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: if kind == ResourceType::Sampler { 4 } else { 8 },
            user_data,
            slot,
        };
        (
            vec![root(RootType::Table, 0, 0), root(RootType::Table, 1, 1)],
            vec![
                range(ResourceType::Srv, 0, 0),
                range(ResourceType::Sampler, 1, 1),
            ],
        )
    }

    #[test]
    fn waterfall_loops_over_per_lane_descriptors_sample_with_each_lanes_own() {
        use crate::resource::tests::{
            WATERFALL_FETCHED_WAVE32, WATERFALL_FETCHED_WAVE64, WATERFALL_PICKED_WAVE32,
        };
        for (words, wave64) in [
            (WATERFALL_FETCHED_WAVE32, false),
            (WATERFALL_FETCHED_WAVE64, true),
            (WATERFALL_PICKED_WAVE32, false),
        ] {
            let (layout, used) = texture_tables();
            let l = lower_wave(words, layout, used, wave64).unwrap();
            // The loop's reads of the first lane became each lane's own
            // dwords: no wave operation is left.
            assert_eq!(l.nonuniform_handles, 1);
            assert!(!l.wave_ops);
        }
    }

    /// [`texture_tables`] with a raw buffer UAV at dword 16 of the first.
    pub(crate) fn texture_and_uav_tables() -> (Vec<RootParam>, Vec<UsedResource>) {
        let (layout, mut used) = texture_tables();
        used.push(UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 16,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        });
        (layout, used)
    }

    #[test]
    fn waterfall_loops_over_descriptors_joined_per_lane_sample_with_each_lanes_own() {
        use crate::resource::tests::{WATERFALL_JOINED_MIXED_WAVE32, WATERFALL_JOINED_WAVE32};
        for words in [WATERFALL_JOINED_WAVE32, WATERFALL_JOINED_MIXED_WAVE32] {
            let (layout, used) = texture_and_uav_tables();
            let l = lower_wave(words, layout, used, false).unwrap();
            // One image handle, from the join's per-lane heap index.
            assert_eq!(l.nonuniform_handles, 1);
            assert!(!l.wave_ops);
        }
    }

    #[test]
    fn scalar_bit_tests_lower() {
        // Each tests one bit of a constant into SCC and branches on it (only
        // code with an effect needs its operands).
        let tail = [
            0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
            0xBE84_0380, // s_mov_b32 s4, 0
            S_ENDPGM,
        ];
        let bit_tests: [&[u32]; 4] = [
            &[0xBE81_0387, 0xBF0C_8301], // s_mov_b32 s1, 7; s_bitcmp0_b32 s1, 3
            &[0xBE81_0387, 0xBF0D_8301], // s_mov_b32 s1, 7; s_bitcmp1_b32 s1, 3
            &[
                0xBE80_0387, // s_mov_b32 s0, 7
                0xBE81_0380, // s_mov_b32 s1, 0
                0xBF0E_8300, // s_bitcmp0_b64 s[0:1], 3
            ],
            &[
                0xBE80_0387, // s_mov_b32 s0, 7
                0xBE81_0380, // s_mov_b32 s1, 0
                0xBF0F_8300, // s_bitcmp1_b64 s[0:1], 3
            ],
        ];
        for head in bit_tests {
            let words: Vec<u32> = head.iter().chain(&tail).copied().collect();
            lowers(&words, 0).unwrap();
        }
    }

    #[test]
    #[ignore = "ours marks joins read through joins only with VICTORY_STRICT_JOINS (40 programs stop otherwise)"]
    fn a_missing_value_stays_missing_through_two_live_joins() {
        let mut words = [
            0xF490_0180,
            0,           // s_memtime s[6:7]
            0xBF06_8000, // s_cmp_eq_u32 s0, 0 (s0 = group id X)
            0xBF85_0001, // skip the first overwrite
            0xBE86_0380, // s_mov_b32 s6, 0
            0xBF06_8101, // s_cmp_eq_u32 s1, 1 (s1 = group id Y)
            0xBF85_0001, // skip the second overwrite
            0xBE86_0381, // s_mov_b32 s6, 1
            0xBF07_8006, // s_cmp_lg_u32 s6, 0
            0xBF85_0001, // use the result to branch
            0xBE83_0380,
            S_ENDPGM,
        ];
        let group_ids_xy = 3 << 7;
        // Compare to a direct read so future timestamp support works in both cases.
        let refusal = |code: &[u32]| match lowers(code, group_ids_xy) {
            Ok(()) => None,
            Err(crate::ShaderError::Unsupported { what, .. }) => Some(what),
            Err(error) => panic!("{error}"),
        };
        let direct = [&words[..2], &words[8..]].concat();
        assert_eq!(refusal(&words), refusal(&direct));
        words[8] = 0xBF07_8000; // read the group id instead; the timestamp is dead
        lowers(&words, group_ids_xy).expect("dead timestamp");
    }

    #[test]
    fn buffer_formats_by_number() {
        // The numbers the disassembler names 8_8_8_8_UNORM, 16_16_SNORM,
        // 2_10_10_10_UNORM, 16_FLOAT, 32_32_32_32_FLOAT.
        assert_eq!(buffer_format(56), Some((&[8, 8, 8, 8][..], Numeric::Unorm)));
        assert_eq!(buffer_format(24), Some((&[16, 16][..], Numeric::Snorm)));
        assert_eq!(
            buffer_format(50),
            Some((&[10, 10, 10, 2][..], Numeric::Unorm))
        );
        assert_eq!(buffer_format(13), Some((&[16][..], Numeric::Float)));
        assert_eq!(
            buffer_format(77),
            Some((&[32, 32, 32, 32][..], Numeric::Float))
        );
        // Invalid, past the table.
        assert_eq!(buffer_format(0), None);
        assert_eq!(buffer_format(78), None);
    }

    #[test]
    fn packed_buffer_formats_by_number() {
        // LLVM's `UfmtGFX10`: 10_11_11 is 30-36, 11_11_10 37-43,
        // 10_10_10_2 44-49. Channels from the lowest bits: R11G11B10_FLOAT
        // is 10_11_11 (Mesa), 10_10_10_2 has the 2-bit channel first.
        assert_eq!(buffer_format(30), Some((&[11, 11, 10][..], Numeric::Unorm)));
        assert_eq!(buffer_format(36), Some((&[11, 11, 10][..], Numeric::Float)));
        assert_eq!(buffer_format(37), Some((&[10, 11, 11][..], Numeric::Unorm)));
        assert_eq!(buffer_format(43), Some((&[10, 11, 11][..], Numeric::Float)));
        assert_eq!(
            buffer_format(44),
            Some((&[2, 10, 10, 10][..], Numeric::Unorm))
        );
        assert_eq!(
            buffer_format(45),
            Some((&[2, 10, 10, 10][..], Numeric::Snorm))
        );
        assert_eq!(
            buffer_format(46),
            Some((&[2, 10, 10, 10][..], Numeric::Uscaled))
        );
        assert_eq!(
            buffer_format(47),
            Some((&[2, 10, 10, 10][..], Numeric::Sscaled))
        );
        assert_eq!(
            buffer_format(48),
            Some((&[2, 10, 10, 10][..], Numeric::Uint))
        );
        assert_eq!(
            buffer_format(49),
            Some((&[2, 10, 10, 10][..], Numeric::Sint))
        );
    }

    /// A half's value (sign, 5-bit exponent biased 15, 10-bit mantissa), as
    /// `legacyF16ToF32` widens it.
    fn half(h: u32) -> f32 {
        let (s, e, m) = ((h >> 15) & 1, (h >> 10) & 31, h & 1023);
        let v = match e {
            0 => m as f32 * 2f32.powi(-24),
            31 if m == 0 => f32::INFINITY,
            31 => f32::NAN,
            _ => (1024 + m) as f32 * 2f32.powi(e as i32 - 25),
        };
        if s == 1 { -v } else { v }
    }

    #[test]
    fn small_floats_widen_as_halves() {
        // Unsigned 11- and 10-bit floats: a 5-bit exponent biased 15 over a
        // 6- or 5-bit mantissa, no sign; values from the D3D/GL spec.
        let f11 = |x: u32| half(x << half_shift(11));
        let f10 = |x: u32| half(x << half_shift(10));
        assert_eq!(f11(0), 0.0);
        assert_eq!(f11(0x001), 2f32.powi(-20)); // smallest denormal
        assert_eq!(f11(0x03F), 63.0 * 2f32.powi(-20)); // largest denormal
        assert_eq!(f11(0x040), 2f32.powi(-14)); // smallest normal
        assert_eq!(f11(0x3C0), 1.0);
        assert_eq!(f11(0x3E0), 1.5);
        assert_eq!(f11(0x7BF), 65024.0); // largest
        assert_eq!(f11(0x7C0), f32::INFINITY);
        assert!(f11(0x7C1).is_nan());
        assert_eq!(f10(0x001), 2f32.powi(-19));
        assert_eq!(f10(0x020), 2f32.powi(-14));
        assert_eq!(f10(0x1E0), 1.0);
        assert_eq!(f10(0x3DF), 64512.0);
        assert_eq!(f10(0x3E0), f32::INFINITY);
        assert!(f10(0x3FF).is_nan());
        // A 16-bit float is a half already, sign included.
        assert_eq!(half(0xBC00 << half_shift(16)), -1.0);
    }

    #[test]
    fn rdna_exact_wave32_lowering_for_anyhit_shaders() {
        use super::{TEST_FORCE_ANYHIT, TEST_HOST_WAVE, TEST_RDNA, with_local_waves};

        let lower_w64 = |words: &[u32]| {
            let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: true,
                vgprs: 32,
                layout: vec![],
                used: vec![],
                io: StageIo::Cs(ComputeIo {
                    rsrc2: 0,
                    threads: [64, 1, 1],
                }),
                code,
            };
            let p = ir::build(&native.code, true, 32).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = io::raise(&p, &native).unwrap();
            lower(&Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: vec![],
                outputs: vec![],
                prims: vec![],
                mesh_stride: 0,
            })
            .expect("lowering succeeds")
        };

        // Plain wave64 shader without cross-lane ops: RDNA AnyHit selects Wave32.
        let plain = [S_ENDPGM];
        // Cross-lane op confined to 32-lane halves (`ds_swizzle_b32 v0, v0 offset:swizzle(QUAD_PERM, 1,0,3,2)`):
        // `!crosses` -> exact Wave32 on RDNA with AnyHit.
        let swizzle = [0xD8D4_80E1, 0x0000_0000, S_ENDPGM];
        // Cross-half op (`v_mbcnt_lo_u32_b32 v0, -1, 0`):
        // stays Wave64 cleanly without `with_local_waves`, lowers to Wave32 under `with_local_waves`.
        let mbcnt = [0xD765_0000, 0x0001_00C1, S_ENDPGM];

        let prev_rdna = TEST_RDNA.replace(Some(super::super::rdna::ALL));
        let prev_wave = TEST_HOST_WAVE.replace(Some(64));
        let prev_ah = TEST_FORCE_ANYHIT.replace(true);

        let l_plain = lower_w64(&plain);
        assert_eq!(l_plain.wave_size, Some(32), "plain RDNA AnyHit should request Wave32");

        let l_swizzle = lower_w64(&swizzle);
        assert_eq!(l_swizzle.wave_size, Some(32), "!crosses RDNA AnyHit should lower to exact Wave32");

        let l_mbcnt_w64 = lower_w64(&mbcnt);
        assert_eq!(
            l_mbcnt_w64.wave_size,
            Some(64),
            "crosses RDNA AnyHit without wave_local must keep Wave64 cleanly (no barriers)"
        );

        let l_mbcnt_local = with_local_waves(|| lower_w64(&mbcnt));
        assert_eq!(
            l_mbcnt_local.wave_size,
            Some(32),
            "crosses RDNA AnyHit under with_local_waves should lower to exact Wave32"
        );

        // Without AnyHit, swizzle stays Wave64 on RDNA (host_max_wave == 64).
        TEST_FORCE_ANYHIT.set(false);
        let l_no_ah = lower_w64(&swizzle);
        assert_eq!(l_no_ah.wave_size, Some(64));

        TEST_FORCE_ANYHIT.set(prev_ah);
        TEST_HOST_WAVE.set(prev_wave);
        TEST_RDNA.set(prev_rdna);
    }

    #[test]
    fn rdna_wave32_mode1_mode2_gating_and_lds_guard() {
        use super::{
            TEST_FORCE_ANYHIT, TEST_HOST_WAVE, TEST_RDNA, TEST_RDNA_WAVE32, wave_local,
            wave_local_strict, with_local_waves, with_local_waves_any,
        };

        let build = |words: &[u32], threads: [u32; 3], rsrc2: u32| {
            let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: true,
                vgprs: 32,
                layout: vec![],
                used: vec![],
                io: StageIo::Cs(ComputeIo { rsrc2, threads }),
                code,
            };
            let p = ir::build(&native.code, true, 32).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = io::raise(&p, &native).unwrap();
            (native, p, st, res, io)
        };
        let lower_cfg = |words: &[u32], threads: [u32; 3], rsrc2: u32| {
            let (native, p, st, res, io) = build(words, threads, rsrc2);
            lower(&Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: vec![],
                outputs: vec![],
                prims: vec![],
                mesh_stride: 0,
            })
            .expect("lowering succeeds")
        };

        let plain = [S_ENDPGM];
        let swizzle = [0xD8D4_80E1, 0x0000_0000, S_ENDPGM];
        let mbcnt = [0xD765_0000, 0x0001_00C1, S_ENDPGM];
        let lds_rsrc2 = 1 << 15; // 512 bytes LDS (128 dwords)

        let prev_rdna = TEST_RDNA.replace(Some(super::super::rdna::ALL));
        let prev_wave = TEST_HOST_WAVE.replace(Some(64));
        let prev_ah = TEST_FORCE_ANYHIT.replace(false);
        let prev_mode = TEST_RDNA_WAVE32.replace(Some(0));

        // Mode 0 (default OFF): no forced Wave32 on non-AnyHit wave64 compute shaders.
        assert_eq!(lower_cfg(&plain, [64, 1, 1], 0).wave_size, None);
        assert_eq!(lower_cfg(&swizzle, [64, 1, 1], 0).wave_size, Some(64));

        // Mode 1: `!crosses` only, strictly gated by `(lds_dwords == 0 || group <= 32)`.
        TEST_RDNA_WAVE32.set(Some(1));
        assert_eq!(lower_cfg(&plain, [64, 1, 1], 0).wave_size, Some(32));
        assert_eq!(lower_cfg(&swizzle, [64, 1, 1], 0).wave_size, Some(32));
        assert_eq!(
            with_local_waves(|| lower_cfg(&mbcnt, [64, 1, 1], 0)).wave_size,
            Some(64),
            "Mode 1 must NOT engage wave_local on crossing ops"
        );
        // LDS guard: group > 32 with LDS must NOT lower to Wave32 (both 1-wave and multi-wave).
        assert_eq!(lower_cfg(&plain, [64, 1, 1], lds_rsrc2).wave_size, Some(64));
        assert_eq!(lower_cfg(&plain, [128, 1, 1], lds_rsrc2).wave_size, None);
        assert_eq!(lower_cfg(&swizzle, [64, 1, 1], lds_rsrc2).wave_size, Some(64));
        // LDS guard allows group <= 32.
        assert_eq!(lower_cfg(&plain, [32, 1, 1], lds_rsrc2).wave_size, Some(32));
        assert_eq!(lower_cfg(&swizzle, [32, 1, 1], lds_rsrc2).wave_size, Some(32));

        // Mode 2: `!crosses` + `wave_local` (never `LOCAL_ANY`, still respects LDS guard).
        TEST_RDNA_WAVE32.set(Some(2));
        assert_eq!(lower_cfg(&swizzle, [64, 1, 1], 0).wave_size, Some(32));
        assert_eq!(lower_cfg(&mbcnt, [64, 1, 1], 0).wave_size, Some(64));
        assert_eq!(
            with_local_waves(|| lower_cfg(&mbcnt, [64, 1, 1], 0)).wave_size,
            Some(32),
            "Mode 2 under with_local_waves lowers wave_local crossing shader to Wave32"
        );
        assert_eq!(
            with_local_waves_any(|| lower_cfg(&mbcnt, [64, 1, 1], 0)).wave_size,
            Some(64),
            "Mode 2 must NEVER engage LOCAL_ANY"
        );
        assert_eq!(
            with_local_waves(|| lower_cfg(&mbcnt, [64, 1, 1], lds_rsrc2)).wave_size,
            Some(64),
            "Mode 2 must respect LDS guard for group > 32"
        );

        // Strict v_readfirstlane_b32 soundness guard for Mode 2:
        // Lane-varying v0 read via v_readfirstlane_b32 is rejected by wave_local_strict.
        let readfirst_varying = [
            (0x3Fu32 << 25) | (0x02u32 << 9) | 256, // v_readfirstlane_b32 s0, v0
            S_ENDPGM,
        ];
        let (_, p_var, st_var, res_var, _) = build(&readfirst_varying, [64, 1, 1], 0);
        assert!(wave_local(&p_var, &st_var).is_ok());
        assert!(
            wave_local_strict(&p_var, &st_var, &res_var).is_err(),
            "Mode 2 wave_local_strict must reject lane-varying v_readfirstlane_b32"
        );

        // Uniform VGPR (copied from scalar s0) read via v_readfirstlane_b32 is accepted.
        let readfirst_uniform = [
            0x7E02_0200,                                           // v_mov_b32 v1, s0
            (0x3Fu32 << 25) | (1u32 << 17) | (0x02u32 << 9) | 257, // v_readfirstlane_b32 s1, v1
            S_ENDPGM,
        ];
        let (_, p_uni, st_uni, res_uni, _) = build(&readfirst_uniform, [64, 1, 1], 0);
        assert!(
            wave_local_strict(&p_uni, &st_uni, &res_uni).is_ok(),
            "Mode 2 wave_local_strict must allow lane_uniform v_readfirstlane_b32"
        );

        TEST_RDNA_WAVE32.set(prev_mode);
        TEST_FORCE_ANYHIT.set(prev_ah);
        TEST_HOST_WAVE.set(prev_wave);
        TEST_RDNA.set(prev_rdna);
    }

    #[test]
    fn sdwa_16bit_dst_unused_sext_lowers_and_reserved_3_is_refused() {
        // VOP2 v_add_f16 (op 0x32) with src0 = 0xF9 (SDWA), vsrc1 = v0, vdst = v2.
        // SDWA word: src0=v0 (0), dst_sel << 8, dst_unused << 11,
        // src0_sel=WORD_0 (4) << 16, src1_sel=WORD_0 (4) << 24.
        // Read v2 via v_readfirstlane_b32 + s_cmp + s_cbranch so v2 is live.
        let run = |dst_sel: u32, dst_unused: u32| {
            let w0 = (0x32u32 << 25) | (2u32 << 17) | (0u32 << 9) | 0xF9;
            let w1 = (4u32 << 24) | (4u32 << 16) | (dst_unused << 11) | (dst_sel << 8);
            let read_v2 = (0x3Fu32 << 25) | (0u32 << 17) | (0x02u32 << 9) | (256 + 2); // v_readfirstlane_b32 s0, v2
            let cmp_s0 = 0xBF00_8000u32; // s_cmp_eq_u32 s0, 0
            let br = 0xBF84_0001u32; // s_cbranch_scc0 +1 (over first s_endpgm)
            let words = [w0, w1, read_v2, cmp_s0, br, S_ENDPGM, S_ENDPGM];
            let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: false,
                vgprs: 4,
                layout: vec![],
                used: vec![],
                io: StageIo::Cs(ComputeIo {
                    rsrc2: 0,
                    threads: [32, 1, 1],
                }),
                code,
            };
            let p = ir::build(&native.code, false, 4).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = io::raise(&p, &native).unwrap();
            lower(&Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: vec![],
                outputs: vec![],
                prims: vec![],
                mesh_stride: 0,
            })
        };

        assert!(run(4, 1).is_ok(), "SDWA WORD_0 + dst_unused=1 (sext) must lower");
        assert!(run(4, 0).is_ok(), "SDWA WORD_0 + dst_unused=0 (pad) must lower");
        assert!(run(4, 2).is_ok(), "SDWA WORD_0 + dst_unused=2 (preserve) must lower");
        assert!(run(5, 1).is_ok(), "SDWA WORD_1 + dst_unused=1 must lower");
        assert!(run(4, 3).is_err(), "SDWA reserved dst_unused=3 must be refused");
        assert!(run(5, 3).is_err(), "SDWA WORD_1 reserved dst_unused=3 must be refused");
        assert!(run(6, 3).is_err(), "SDWA DWORD reserved dst_unused=3 must be refused");
    }

    #[test]
    fn compute_dispatch_spread_groups_and_prologue_words() {
        use super::super::{USER_DISPATCH_SPREAD, spread_groups};
        // Direct spread_groups math (#2312).
        assert_eq!(spread_groups(65_535, 1, 1, true), (0, 65_535, 65_535, 1, 1));
        assert_eq!(spread_groups(65_536, 1, 1, true), (32_768, 65_536, 32_768, 1, 2));
        assert_eq!(spread_groups(115_200, 1, 1, true), (57_600, 115_200, 57_600, 1, 2));
        assert_eq!(spread_groups(115_200, 1, 2, true), (0, 115_200, 115_200, 1, 2));
        assert_eq!(spread_groups(115_200, 1, 1, false), (0, 115_200, 115_200, 1, 1));

        // Compute shader reading group id x (s0 with TGID_X_EN) emits adjacent
        // USER_DISPATCH_SPREAD dwords 0 (row) and 1 (asked).
        let words = [0x7E00_0200u32, S_ENDPGM]; // v_mov_b32 v0, s0; s_endpgm
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 1 << 7, // TGID_X_EN, 0 user SGPRs
                threads: [1, 1, 1],
            }),
            code,
        };
        let p = ir::build(&native.code, false, 4).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let l = lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        })
        .expect("compute shader reading GroupId(0) must lower with spread prologue");
        let spread = RootType::Other(USER_DISPATCH_SPREAD);
        let row = l.user_data.iter().find(|u| u.root == spread && u.dword == 0).expect("row dword");
        let asked = l.user_data.iter().find(|u| u.root == spread && u.dword == 1).expect("asked dword");
        assert_eq!(asked.index, row.index + 1, "spread dwords must be adjacent");
    }

    #[test]
    fn hoists_loop_invariant_strides_and_fetched_handles() {
        // 1) ResourceHeap buffer descriptor loaded before a 2-block branch/loop,
        //    indexed in two separate dominated blocks -> SLOT_STRIDES hoisted and
        //    emitted once in load.0's tail block.
        let stride_words = [
            0xBE84_0300, // s_mov_b32 s4, s0 (ResourceHeap base)
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null
            0xBF06_8001, // s_cmp_eq_u32 s1, 0 (split into two dominated blocks)
            0xBF84_0004, // s_cbranch_scc0 +4 -> second load block
            0xE030_2000,
            0x8002_0100, // buffer_load_dword v1, v0, s[8:11], 0 idxen (block A)
            0xD834_0000,
            0x0000_0100, // ds_write_b32 v0, v1
            0xE030_2000,
            0x8002_0200, // buffer_load_dword v2, v0, s[8:11], 0 idxen (block B)
            0xD834_0000,
            0x0000_0200, // ds_write_b32 v0, v2
            S_ENDPGM,
        ];
        let layout = vec![
            root(RootType::ResourceHeap, 0, 0),
            root(RootType::Constants, 1, 1),
        ];
        let mut l = lower_with(&stride_words, layout, vec![]).expect("stride hoist lowers");
        assert_eq!(
            l.stride_loads, 1,
            "loop/branch-invariant SLOT_STRIDES load should hoist to load.0 and emit once"
        );
        #[cfg(windows)]
        if let Ok(mut v) = super::super::validator::Validator::load(None) {
            v.validate(&mut l.dxil).expect("hoisted stride DXIL must pass validation");
        }

        // 2) Loop-invariant Source::Fetched descriptor (global_load_dwordx4 in block 0,
        //    used across two separate dominated waterfall loop blocks) -> hoisted and
        //    cached once in load.0's tail block (1 nonuniform handle instead of 2).
        let base = crate::resource::tests::WATERFALL_FETCHED_WAVE32;
        let save_exec = base
            .iter()
            .position(|&w| w == 0xBE94_037E)
            .expect("s_mov_b32 s20, exec_lo");
        let endpgm = base
            .iter()
            .position(|&w| w == S_ENDPGM)
            .expect("s_endpgm");
        let mut fetched_words = base[..endpgm].to_vec();
        fetched_words.extend_from_slice(&base[save_exec..endpgm]);
        fetched_words.push(S_ENDPGM);
        let (tex_layout, tex_used) = texture_tables();
        let mut lf =
            lower_with(&fetched_words, tex_layout, tex_used).expect("fetched handle hoist lowers");
        assert_eq!(
            lf.nonuniform_handles, 1,
            "loop-invariant Source::Fetched handle should hoist to load.0 and emit once"
        );
        #[cfg(windows)]
        if let Ok(mut v) = super::super::validator::Validator::load(None) {
            v.validate(&mut lf.dxil).expect("hoisted fetched handle DXIL must pass validation");
        }
    }

    #[test]
    fn lds_accumulator_inits_are_hoisted() {
        let layout = vec![root(RootType::Constants, 0, 0)];
        let make = |max_start: u32, stray: bool, atomics: bool| {
            let mut body = vec![
                0xBE8C_047E, // s_mov_b64 s[12:13], exec
                0x7DD2_0080, // v_cmpx_eq_u32 exec, 0, v0
                0x7E06_02FF, max_start, // v_mov_b32 v3, max_start
                0x7E08_02C1, // v_mov_b32 v4, -1
                0x7E0A_0280, // v_mov_b32 v5, 0
                0xD838_0100, 0x0004_0305, // ds_write2_b32 v5, v3, v4 offset1:1
                0xBEFE_040C, // s_mov_b64 exec, s[12:13]
                0x7E0A_0280, // v_mov_b32 v5, 0
            ];
            if stray {
                body.extend([0xD834_0000, 0x0000_0000]); // ds_write_b32 v0, v0
            }
            if atomics {
                body.extend([
                    0xD81C_0004, 0x0000_0005, // ds_min_u32 v5, v0 offset:4
                    0xD820_0000, 0x0000_0005, // ds_max_u32 v5, v0
                ]);
            }
            body.push(S_ENDPGM);
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: true,
                vgprs: 16,
                layout: layout.clone(),
                used: vec![],
                io: StageIo::Cs(ComputeIo { rsrc2: (1 << 15) | (4 << 1), threads: [64, 1, 1] }),
                code: body.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = crate::spill::build(&native).expect("spill");
            super::lds_init_hoists(&p, 128)
        };
        assert_eq!(make(0, false, true), [(0, 0), (1, u32::MAX)]);
        assert_eq!(make(5, false, true), [(1, u32::MAX)]);
        assert_eq!(make(0, false, false), []);
        assert_eq!(make(0, true, true), []);
    }

    #[test]
    fn loop_limit_elided_only_for_provably_constant_bounded_monotonic_loops() {
        use super::TEST_LOOP_LIMIT_ENABLED;

        let layout = || vec![root(RootType::Constants, 0, 0)];

        // 1) Constant-bounded monotonic ascending loop: i = 0; do { i += 1; } while (i < 8);
        let const_asc = [
            0xBE84_0380, // s_mov_b32 s4, 0
            0x8004_8104, // loop: s_add_u32 s4, s4, 1
            0xBF0A_8804, // s_cmp_lt_u32 s4, 8
            0xBF85_FFFD, // s_cbranch_scc1 loop
            S_ENDPGM,
        ];
        let mut l_asc = lower_with(&const_asc, layout(), vec![]).expect("const_asc lowers");
        assert_eq!(
            l_asc.loop_counters, 0,
            "constant-bounded ascending monotonic loop should elide LOOP_LIMIT counter"
        );
        #[cfg(windows)]
        if let Ok(mut v) = super::super::validator::Validator::load(None) {
            v.validate(&mut l_asc.dxil).expect("const_asc DXIL must validate");
        }

        // 2) Constant-bounded monotonic descending loop: i = 8; do { i -= 1; } while (i != 0);
        let const_desc = [
            0xBE84_0388, // s_mov_b32 s4, 8
            0x8084_8104, // loop: s_sub_u32 s4, s4, 1
            0xBF07_8004, // s_cmp_lg_u32 s4, 0
            0xBF85_FFFD, // s_cbranch_scc1 loop
            S_ENDPGM,
        ];
        let mut l_desc = lower_with(&const_desc, layout(), vec![]).expect("const_desc lowers");
        assert_eq!(
            l_desc.loop_counters, 0,
            "constant-bounded descending monotonic loop should elide LOOP_LIMIT counter"
        );
        #[cfg(windows)]
        if let Ok(mut v) = super::super::validator::Validator::load(None) {
            v.validate(&mut l_desc.dxil).expect("const_desc DXIL must validate");
        }

        // 3) Dynamic-bound loop: i = 0; do { i += 1; } while (i < s0);
        let dyn_bound = [
            0xBE84_0380, // s_mov_b32 s4, 0
            0x8004_8104, // loop: s_add_u32 s4, s4, 1
            0xBF0A_0004, // s_cmp_lt_u32 s4, s0
            0xBF85_FFFD, // s_cbranch_scc1 loop
            S_ENDPGM,
        ];
        let l_dyn = lower_with(&dyn_bound, layout(), vec![]).expect("dyn_bound lowers");
        assert_eq!(
            l_dyn.loop_counters, 1,
            "dynamic-bound loop MUST keep its LOOP_LIMIT safety counter"
        );

        // 4) Stride-mismatch / non-terminating loop: i = 0; do { i += 2; } while (i != 5);
        let stride_miss = [
            0xBE84_0380, // s_mov_b32 s4, 0
            0x8004_8204, // loop: s_add_u32 s4, s4, 2
            0xBF07_8504, // s_cmp_lg_u32 s4, 5
            0xBF85_FFFD, // s_cbranch_scc1 loop
            S_ENDPGM,
        ];
        let l_miss = lower_with(&stride_miss, layout(), vec![]).expect("stride_miss lowers");
        assert_eq!(
            l_miss.loop_counters, 1,
            "stride-mismatch loop that misses bound MUST keep its LOOP_LIMIT counter"
        );

        // 5) Wrapping loop: i = 0xFFFF_FFFE (-2); do { i += 2; } while (i < 4);
        let wrapping = [
            0xBE84_03C2, // s_mov_b32 s4, -2
            0x8004_8204, // loop: s_add_u32 s4, s4, 2 (wraps u32::MAX -> 0)
            0xBF0A_8404, // s_cmp_lt_u32 s4, 4
            0xBF85_FFFD, // s_cbranch_scc1 loop
            S_ENDPGM,
        ];
        let l_wrap = lower_with(&wrapping, layout(), vec![]).expect("wrapping lowers");
        assert_eq!(
            l_wrap.loop_counters, 1,
            "wrapping induction loop MUST keep its LOOP_LIMIT counter"
        );

        // 6) Conditional multi-step loop: i = 0; do { if (s0 == 0) i += 1; i += 1; } while (i < 8);
        let multi_step = [
            0xBE84_0380, // s_mov_b32 s4, 0
            0xBF06_8000, // loop: s_cmp_eq_u32 s0, 0
            0xBF84_0001, // s_cbranch_scc0 +1 (skip extra +1)
            0x8004_8104, // s_add_u32 s4, s4, 1
            0x8004_8104, // s_add_u32 s4, s4, 1
            0xBF0A_8804, // s_cmp_lt_u32 s4, 8
            0xBF85_FFFA, // s_cbranch_scc1 loop (-6 dwords)
            S_ENDPGM,
        ];
        let l_multi = lower_with(&multi_step, layout(), vec![]).expect("multi_step lowers");
        assert_eq!(
            l_multi.loop_counters, 1,
            "conditional multi-step loop MUST keep its LOOP_LIMIT counter"
        );

        // 7) Explicit VICTORY_LOOP_LIMIT=0 benchmark switch disables dynamic loop counters
        //    and alters translation_fingerprint().
        let fp_on = super::super::translation_fingerprint();
        let prev = TEST_LOOP_LIMIT_ENABLED.replace(Some(false));
        let fp_off = super::super::translation_fingerprint();
        let l_off = lower_with(&dyn_bound, layout(), vec![]).expect("dyn_bound with switch=0 lowers");
        TEST_LOOP_LIMIT_ENABLED.set(prev);
        assert_eq!(
            l_off.loop_counters, 0,
            "VICTORY_LOOP_LIMIT=0 must disable loop counters on dynamic loops"
        );
        assert_ne!(
            fp_on, fp_off,
            "VICTORY_LOOP_LIMIT=0 must be reflected in translation_fingerprint()"
        );
    }

    #[test]
    fn dead_bvh_lds_writes_only_elides_when_all_lds_readers_are_lifted() {
        use super::dead_bvh_lds_writes;
        use crate::ir::{Block, Exit, Inst, Program, Reg, Value};
        use std::collections::HashSet;

        let decode_one = |words: &[u32]| {
            let mut bytes = Vec::with_capacity((words.len() + 1) * 4);
            for &w in words {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            bytes.extend_from_slice(&S_ENDPGM.to_le_bytes());
            let m = crate::gfx10::decode(&bytes)
                .expect("valid GFX10 inst")
                .into_iter()
                .next()
                .unwrap();
            let fields = m.fields(false);
            Inst {
                machine: m,
                fields,
                reads: vec![],
                writes: vec![],
                wait: 0,
            }
        };

        // ds_write_b32 v0, v1 (sentinel store), ds_read_b32 v2, v0 (stack pop).
        let ds_write = || decode_one(&[0xD834_0000, 0x0000_0100]);
        let ds_read = || {
            let mut inst = decode_one(&[0xD8D8_0000, 0x0200_0000]);
            inst.writes.push((Reg::V(2), Value(9)));
            inst
        };

        let make_prog = |lifted_lds: bool, live_read: bool| Program {
            wave64: false,
            vgprs: 8,
            blocks: vec![
                // Block 0: pre-loop sentinel `ds_write_b32 v0, -1`
                Block {
                    offset: 0,
                    preds: vec![],
                    phis: vec![],
                    insts: vec![ds_write()],
                    exit: Exit::Jump(1),
                },
                // Block 1: lifted BVH loop entry
                Block {
                    offset: 8,
                    preds: vec![0, 2],
                    phis: vec![],
                    insts: vec![],
                    exit: Exit::Branch {
                        taken: 2,
                        not_taken: 3,
                    },
                },
                // Block 2: lifted BVH loop body (uses `@lds` when `lifted_lds`)
                Block {
                    offset: 12,
                    preds: vec![1],
                    phis: vec![],
                    insts: if lifted_lds { vec![ds_read()] } else { vec![] },
                    exit: Exit::Jump(1),
                },
                // Block 3: post-loop exit (optionally has live `ds_read_b32`)
                Block {
                    offset: 20,
                    preds: vec![1],
                    phis: vec![],
                    insts: if live_read { vec![ds_read()] } else { vec![] },
                    exit: Exit::End,
                },
            ],
            inputs: vec![],
        };

        let ray_entries: HashSet<usize> = [1].into_iter().collect();
        let ray_skipped: HashSet<usize> = [2].into_iter().collect();

        // 1) All `@lds` reads are inside lifted BVH blocks -> pre-loop sentinel `ds_write_b32` elided.
        let p_dead = make_prog(true, false);
        let dead = dead_bvh_lds_writes(&p_dead, &ray_entries, &ray_skipped)
            .expect("dead sentinel store must be elided");
        assert_eq!(dead, [(0, 0)].into_iter().collect());

        // 2) Live `ds_read_b32` remains outside lifted loops -> keep `@lds` and sentinel store.
        let p_live = make_prog(true, true);
        assert!(
            dead_bvh_lds_writes(&p_live, &ray_entries, &ray_skipped).is_none(),
            "must never elide @lds when a non-lifted block still reads @lds"
        );

        // 3) No lifted loops -> never elide write-only LDS (preserves non-RT tests).
        let empty = HashSet::new();
        assert!(dead_bvh_lds_writes(&p_dead, &empty, &empty).is_none());

        // 4) Lifted loop did not touch LDS -> leave LDS untouched.
        let p_no_bvh_lds = make_prog(false, false);
        assert!(dead_bvh_lds_writes(&p_no_bvh_lds, &ray_entries, &ray_skipped).is_none());
    }

    #[test]
    fn candidate_ray_t_cse_hoists_to_anyhit_bridge_and_validates() {
        use super::super::bitcode::{Bin, Term, pred};
        use super::super::rayquery_lift::{
            AnyHitInfo, CandidateInput, RayInput, RayLoop, RayLoopKind, RayOutput,
            RayOutputBinding, RayTemplate, ResolvedRayInputs, emit_ray_loop, ray_flag,
        };
        use super::Lower;
        use crate::ir::Value;
        use std::collections::HashMap;

        let code: Vec<u8> = [S_ENDPGM].iter().flat_map(|w| w.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                threads: [8, 8, 1],
                rsrc2: 0,
            }),
            code,
        };
        let prog = ir::build(&native.code, false, 8).unwrap();
        let st = structure::structure(&prog).unwrap();
        let io_info = io::raise(&prog, &native).unwrap();
        let res = resource::track(&prog, &native.layout, native.stage, Some(&st)).unwrap();
        let parts = Parts {
            p: &prog,
            st: &st,
            io: &io_info,
            res: &res,
            native: &native,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        };
        let bad = HashMap::new();
        let mut lower = Lower::new(&parts, &bad);

        let entry = lower.s.entry;
        let ah_head = lower.s.m.new_block();
        let ah_left = lower.s.m.new_block();
        let ah_right = lower.s.m.new_block();
        let ah_tail = lower.s.m.new_block();
        let exit = lower.s.m.new_block();
        let tlas = lower.s.rtas_root_srv_handle(entry, 0);

        let flags = ray_flag::CULL_BACK_FACING_TRIANGLES | ray_flag::SKIP_PROCEDURAL_PRIMITIVES;
        let rl = RayLoop {
            rq_group: 0,
            entry_block: 1,
            exit_block: 3,
            exit_pred: 1,
            skipped_blocks: vec![],
            template: RayTemplate::Bvh64,
            kind: RayLoopKind::AnyHit(AnyHitInfo {
                opacity_block: 1,
                entry_block: 2,
                tail_block: 2,
                body_blocks: vec![2],
                skipped_tail_insts: vec![],
                accept_mask: Value(20),
                accept_invert: false,
                accept_first_hit: false,
                inputs: vec![
                    (Value(15), CandidateInput::RayT),
                    (Value(16), CandidateInput::Bary(0)),
                ],
                const_lane_atoms: vec![],
                state_vars: vec![],
                cand_meta_loads: vec![],
            }),
            tlas_load: (0, 0),
            tlas_root_load: None,
            active_ray_mask: None,
            origin: [RayInput::Val(Value(1)); 3],
            t_min: None,
            dir: [RayInput::Val(Value(2)); 3],
            t_max: RayInput::Val(Value(3)),
            instance_mask: RayInput::Const(0xFF),
            ray_flags: RayInput::Const(flags),
            outputs: vec![RayOutputBinding {
                value: Value(10),
                output: RayOutput::CommittedStatusTriNode,
                fallback: Some(Value(0)),
            }],
            committed_meta_loads: vec![],
        };

        let rq = lower.s.allocate_ray_query(entry, flags);
        let zero = lower.s.m.i32(0);
        let one_f = lower.s.m.i32(1.0f32.to_bits());
        let ten_f = lower.s.m.i32(10.0f32.to_bits());
        let inputs = ResolvedRayInputs {
            rq,
            rq_opaque: None,
            two_pass_early_fields: None,
            tlas,
            active_ray: None,
            origin: [zero, zero, zero],
            t_min: None,
            dir: [one_f, zero, zero],
            t_max: ten_f,
            instance_mask: None,
            ray_flags: None,
            group_const_flags: flags,
            group_opaque_const_flags: 0,
            fbt_split_mask: 0,
            init_min_front_t: None,
            anyhit_inits: vec![],
            anyhit_entry_dxil: Some(ah_head),
            fallbacks: HashMap::new(),
        };

        let emitted = emit_ray_loop(&mut lower.s, entry, exit, &rl, &inputs);
        let pending = emitted.pending_anyhit.expect("pending anyhit");
        let bridge = pending.anyhit_bridge_blk;

        // Materialize `CandidateInput::RayT` from TWO separate sibling blocks inside AnyHit:
        // both must share the single SSA value hoisted into `anyhit_bridge_blk`.
        let cond = lower.s.m.cmp(ah_head, pred::NE, one_f, zero);
        lower.s.m.terminate(ah_head, Term::CondBr(cond, ah_left, ah_right));

        let t_left = lower.materialize_cand_input(ah_left, bridge, rq, CandidateInput::RayT);
        let b_left = lower.materialize_cand_input(ah_left, bridge, rq, CandidateInput::Bary(0));
        lower.s.m.terminate(ah_left, Term::Br(ah_tail));

        let t_right = lower.materialize_cand_input(ah_right, bridge, rq, CandidateInput::RayT);
        let b_right = lower.materialize_cand_input(ah_right, bridge, rq, CandidateInput::Bary(0));
        lower.s.m.terminate(ah_right, Term::Br(ah_tail));

        assert_eq!(
            t_left, t_right,
            "CandidateTriangleRayT must be CSE'd once per Proceed() iteration in anyhit_bridge_blk"
        );
        assert_ne!(
            b_left, b_right,
            "Barycentrics remain lazy per-block so skipped branches avoid extra queries"
        );

        let sum = lower.s.m.bin(ah_tail, Bin::Add, t_left, t_right);
        let accept = lower.s.m.cmp(ah_tail, pred::NE, sum, zero);
        lower
            .s
            .m
            .terminate(ah_tail, Term::CondBr(accept, pending.do_commit_blk, pending.latch_blk));
        lower.s.m.terminate(exit, Term::Ret);

        let mut dxbc = lower.s.finish();
        assert!(dxbc.starts_with(b"DXBC"));
        #[cfg(windows)]
        if let Ok(mut v) = super::super::validator::Validator::load(None) {
            v.validate(&mut dxbc)
                .expect("CSE'd CandidateTriangleRayT DXIL must pass dxil.dll validation");
        }
    }

    #[test]
    fn committed_status_and_cand_bary_deduplicate_along_dominator_chain() {
        use super::super::rayquery_lift::{CandidateInput, RayMetaKind, ray_flag};
        use super::Lower;
        use std::collections::HashMap;

        let code: Vec<u8> = [S_ENDPGM].iter().flat_map(|w| w.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                threads: [8, 8, 1],
                rsrc2: 0,
            }),
            code,
        };
        let prog = ir::build(&native.code, false, 8).unwrap();
        let st = structure::structure(&prog).unwrap();
        let io_info = io::raise(&prog, &native).unwrap();
        let res = resource::track(&prog, &native.layout, native.stage, Some(&st)).unwrap();
        let parts = Parts {
            p: &prog,
            st: &st,
            io: &io_info,
            res: &res,
            native: &native,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        };
        let bad = HashMap::new();
        let mut lower = Lower::new(&parts, &bad);

        let entry = lower.s.entry;
        let dom_blk = lower.s.m.new_block();
        let child_blk = lower.s.m.new_block();
        let rq = lower.s.allocate_ray_query(entry, ray_flag::CULL_OPAQUE);
        let q1 = lower.s.allocate_ray_query(entry, ray_flag::CULL_NON_OPAQUE);

        // Simulate IR dominator chain: 0 -> 1 -> 2 (all in the same AnyHit body for bary test).
        lower.idom = vec![0, 0, 1];
        lower.ray_anyhit_blocks.insert(1, 0);
        lower.ray_anyhit_blocks.insert(2, 0);
        lower.ray_group_entries = vec![std::collections::HashSet::new()];

        // 1) Dominating-block `CandidateTriangleBarycentrics` dedup: block 2 reuses block 1's query.
        lower.cur_ir = 1;
        lower.cur = dom_blk;
        let b1 = lower.materialize_cand_input(dom_blk, entry, rq, CandidateInput::Bary(0));
        lower.cur_ir = 2;
        lower.cur = child_blk;
        let b2 = lower.materialize_cand_input(child_blk, entry, rq, CandidateInput::Bary(0));
        assert_eq!(
            b1, b2,
            "CandidateTriangleBarycentrics in dominated IR block must reuse dominating query"
        );

        // 2) `CommittedStatus` dedup: calling `committed_two_pass_preds` in block 1 and dominated
        //    block 2 returns the exact same cached `(use_q2, use_q1)` SSA values.
        lower.cur_ir = 1;
        lower.cur = dom_blk;
        let p1 = lower.committed_two_pass_preds((1, 0), 0, rq, q1);
        let p1_again = lower.committed_two_pass_preds((1, 1), 0, rq, q1);
        assert_eq!(p1, p1_again, "same-block CommittedStatus must be cached");
        lower.cur_ir = 2;
        lower.cur = child_blk;
        let p2 = lower.committed_two_pass_preds((2, 0), 0, rq, q1);
        assert_eq!(p1, p2, "dominated-block CommittedStatus must reuse cached predicates");

        // 3) `committed_meta_cache` lookup reuses same/dominating block metadata queries.
        let fake_val = vec![lower.s.m.i32(42)];
        lower
            .committed_meta_cache
            .insert((0, 1, RayMetaKind::GeometryIndexShl8, 1), fake_val.clone());
        assert_eq!(
            lower.lookup_committed_meta(0, 2, RayMetaKind::GeometryIndexShl8, 1),
            Some(fake_val),
            "dominated-block committed metadata query must hit cache"
        );
    }

    #[test]
    fn vgpr_diet_suppresses_anyhit_handle_hoisting_and_sinks_ray_t_to_lca() {
        use super::super::rayquery_lift::{AnyHitInfo, CandidateInput};
        use super::{Lower, TEST_NATIVE_RT_NO_HOIST_ANYHIT};
        use crate::ir::{Block, Exit, Inst, Program, Reg, Value};
        use std::collections::HashMap;

        // 1) Verify `VICTORY_NATIVE_RT_NO_HOIST_ANYHIT` toggles `host_settings()` & fingerprint.
        let prev = TEST_NATIVE_RT_NO_HOIST_ANYHIT.replace(Some(true));
        let hs_on = super::host_settings();
        let fp_on = super::super::translation_fingerprint();
        TEST_NATIVE_RT_NO_HOIST_ANYHIT.set(Some(false));
        let hs_off = super::host_settings();
        let fp_off = super::super::translation_fingerprint();
        assert_ne!(hs_on, hs_off, "VICTORY_NATIVE_RT_NO_HOIST_ANYHIT must update host_settings()");
        assert_ne!(fp_on, fp_off, "VICTORY_NATIVE_RT_NO_HOIST_ANYHIT must update translation_fingerprint()");

        // 2) Verify `skip_hoist_in_anyhit` suppresses hoisting inside `AnyHit` bodies when ON.
        let code: Vec<u8> = [S_ENDPGM].iter().flat_map(|w| w.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                threads: [8, 8, 1],
                rsrc2: 0,
            }),
            code,
        };
        let prog = ir::build(&native.code, false, 8).unwrap();
        let st = structure::structure(&prog).unwrap();
        let io_info = io::raise(&prog, &native).unwrap();
        let res = resource::track(&prog, &native.layout, native.stage, Some(&st)).unwrap();
        let parts = Parts {
            p: &prog,
            st: &st,
            io: &io_info,
            res: &res,
            native: &native,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        };
        let bad = HashMap::new();
        let mut lower = Lower::new(&parts, &bad);
        lower.has_anyhit_loop = true;
        lower.ray_anyhit_blocks.insert(2, 0);
        lower.cur_ir = 2;

        TEST_NATIVE_RT_NO_HOIST_ANYHIT.set(Some(true));
        assert!(
            lower.skip_hoist_in_anyhit(),
            "inside AnyHit body with VICTORY_NATIVE_RT_NO_HOIST_ANYHIT=1, hoisting must be suppressed"
        );
        lower.cur_ir = 0;
        assert!(
            !lower.skip_hoist_in_anyhit(),
            "outside AnyHit body, descriptor hoisting stays active"
        );
        lower.cur_ir = 2;
        TEST_NATIVE_RT_NO_HOIST_ANYHIT.set(Some(false));
        assert!(
            !lower.skip_hoist_in_anyhit(),
            "VICTORY_NATIVE_RT_NO_HOIST_ANYHIT=0 re-enables handle hoisting inside AnyHit"
        );
        TEST_NATIVE_RT_NO_HOIST_ANYHIT.set(prev);

        // 3) Verify `anyhit_ray_t_hoist_block` sinks `CandidateInput::RayT` to the cold branch's
        //    LCA dominator block when `RayT` is only read in child blocks (3, 4) dominated by 2.
        let m = crate::gfx10::decode(&S_ENDPGM.to_le_bytes()).unwrap().pop().unwrap();
        let fields = m.fields(false);
        let dummy_read = |v: Value| Inst {
            machine: m.clone(),
            fields: fields.clone(),
            reads: vec![(Reg::V(0), v)],
            writes: vec![],
            wait: 0,
        };
        let ray_t_val = Value(99);
        // AnyHit sub-CFG: 1 (entry) -> 2 (cold branch) -> {3, 4} (both read ray_t_val) -> 5 (tail).
        let ah_prog = Program {
            wave64: false,
            vgprs: 8,
            blocks: vec![
                Block { offset: 0, preds: vec![], phis: vec![], insts: vec![], exit: Exit::Jump(1) },
                Block { offset: 4, preds: vec![0], phis: vec![], insts: vec![], exit: Exit::Branch { taken: 2, not_taken: 5 } },
                Block { offset: 8, preds: vec![1], phis: vec![], insts: vec![], exit: Exit::Branch { taken: 3, not_taken: 4 } },
                Block { offset: 12, preds: vec![2], phis: vec![], insts: vec![dummy_read(ray_t_val)], exit: Exit::Jump(5) },
                Block { offset: 16, preds: vec![2], phis: vec![], insts: vec![dummy_read(ray_t_val)], exit: Exit::Jump(5) },
                Block { offset: 20, preds: vec![1, 3, 4], phis: vec![], insts: vec![], exit: Exit::End },
            ],
            inputs: vec![],
        };
        let order = ir::reverse_postorder(&ah_prog.blocks);
        lower.rpo = vec![0; ah_prog.blocks.len()];
        for (i, &b) in order.iter().enumerate() {
            lower.rpo[b] = i;
        }
        lower.idom = ir::idoms(&ah_prog.blocks, &order, &lower.rpo);
        let bridge_dxil = lower.s.m.new_block();
        let cold_dxil = lower.s.m.new_block();
        lower.block = vec![None, Some(lower.s.m.new_block()), Some(cold_dxil), Some(lower.s.m.new_block()), Some(lower.s.m.new_block()), Some(lower.s.m.new_block())];
        let ah = AnyHitInfo {
            opacity_block: 0,
            entry_block: 1,
            tail_block: 5,
            body_blocks: vec![1, 2, 3, 4, 5],
            skipped_tail_insts: vec![],
            accept_mask: Value(1),
            accept_invert: false,
            accept_first_hit: false,
            inputs: vec![(ray_t_val, CandidateInput::RayT)],
            const_lane_atoms: vec![],
            state_vars: vec![],
            cand_meta_loads: vec![],
        };
        assert_eq!(
            lower.anyhit_ray_t_hoist_block(&ah_prog, &ah, ray_t_val, bridge_dxil),
            cold_dxil,
            "RayT read only under cold branch (blocks 3 & 4) must sink to LCA block 2"
        );
    }

    #[test]
    fn narrow_barrier_uses_cfg_uav_reachability_and_waitcnt() {
        const S_BARRIER: u32 = 0xBF8A_0000;
        const S_WAITCNT_LGKM0: u32 = 0xBF8C_C07F; // s_waitcnt lgkmcnt(0)
        // s_waitcnt_vscnt null, 0: SOPK op=0x17, sdst=null(125=0x7D), imm=0
        const S_WAITCNT_VSCNT0: u32 = (0xB << 28) | (0x17 << 23) | (0x7D << 16);
        let table_uav_layout = || vec![root(RootType::ResourceHeap, 0, 0), root(RootType::Constants, 1, 1)];
        let lower_table_cs = |words: &[u32]| {
            let mut l = lower_with(words, table_uav_layout(), vec![])
                .expect("narrow_barrier CS lowers");
            #[cfg(windows)]
            if let Ok(mut v) = super::super::validator::Validator::load(None) {
                v.validate(&mut l.dxil)
                    .expect("narrow_barrier DXIL must pass dxil.dll validation");
            }
            l
        };

        // Preamble: load UAV descriptor from table s0 into s[8:11].
        let pre: [u32; 4] = [
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null
        ];
        // MUBUF op=0x1C (buffer_store_dword) v1, v0, s[8:11], 0 offen
        let store_plain: [u32; 2] = [0xE070_1000, 0x8002_0100];
        // MUBUF op=0x1C with glc=1 (bit 14 in word0)
        let store_glc: [u32; 2] = [0xE070_5000, 0x8002_0100];
        // MUBUF op=0x0C (buffer_load_dword) v2, v0, s[8:11], 0 offen
        let load_uav: [u32; 2] = [0xE030_1000, 0x8002_0200];
        // ds_write_b32 v0, v1 / ds_read_b32 v2, v0
        let ds_write: [u32; 2] = [0xD834_0000, 0x0000_0100];
        let ds_read: [u32; 2] = [0xD8D8_0000, 0x0200_0000];

        // (a) LDS-only barrier BEFORE any UAV store -> mode 9 (SyncThreadGroup | TGSMFence).
        let mut lds_before_uav = Vec::new();
        lds_before_uav.extend_from_slice(&pre);
        lds_before_uav.extend_from_slice(&ds_write);
        lds_before_uav.push(S_WAITCNT_LGKM0);
        lds_before_uav.push(S_BARRIER);
        lds_before_uav.extend_from_slice(&ds_read);
        lds_before_uav.extend_from_slice(&store_plain);
        lds_before_uav.push(S_ENDPGM);
        let l_a = lower_table_cs(&lds_before_uav);
        assert_eq!(
            l_a.barrier_modes,
            vec![9],
            "LDS-only barrier before any UAV store must narrow to mode 9"
        );

        // (b) Barrier after glc UAV store inside a loop back-edge -> stays mode 11.
        let mut loop_uav = Vec::new();
        loop_uav.extend_from_slice(&pre);
        loop_uav.push(0xBE86_0380); // s_mov_b32 s6, 0
        // loop header (back-edge target = -8 dwords from branch):
        loop_uav.extend_from_slice(&ds_write); // 2 dwords
        loop_uav.push(S_BARRIER); // 1 dword
        loop_uav.extend_from_slice(&store_glc); // 2 dwords
        loop_uav.push(S_WAITCNT_VSCNT0); // 1 dword
        loop_uav.push(0x8006_8106); // s_add_u32 s6, s6, 1 (1 dword)
        loop_uav.push(0xBF0A_8406); // s_cmp_lt_u32 s6, 4 (1 dword)
        loop_uav.push(0xBF85_FFF7); // s_cbranch_scc1 -9 (jumps back to ds_write)
        loop_uav.push(S_ENDPGM);
        let l_b = lower_table_cs(&loop_uav);
        assert_eq!(
            l_b.barrier_modes,
            vec![11],
            "barrier reached by glc UAV store on loop back-edge must stay mode 11"
        );

        // (c) Non-glc, non-atomic UAV store + vscnt before barrier, UAV load after -> mode 13.
        let mut tg_uav = Vec::new();
        tg_uav.extend_from_slice(&pre);
        tg_uav.extend_from_slice(&store_plain);
        tg_uav.push(S_WAITCNT_VSCNT0);
        tg_uav.push(S_BARRIER);
        tg_uav.extend_from_slice(&load_uav);
        tg_uav.extend_from_slice(&ds_write);
        tg_uav.push(S_ENDPGM);
        let l_c = lower_table_cs(&tg_uav);
        assert_eq!(
            l_c.barrier_modes,
            vec![13],
            "threadgroup-local UAV store + vscnt before barrier with UAV load after narrows to mode 13"
        );

        // (d) UAV store NOT waited by vscnt/vmcnt before lgkmcnt-only barrier -> mode 9.
        let mut lgkm_only = Vec::new();
        lgkm_only.extend_from_slice(&pre);
        lgkm_only.extend_from_slice(&store_plain);
        lgkm_only.extend_from_slice(&ds_write);
        lgkm_only.push(S_WAITCNT_LGKM0);
        lgkm_only.push(S_BARRIER);
        lgkm_only.extend_from_slice(&ds_read);
        lgkm_only.extend_from_slice(&load_uav);
        lgkm_only.push(S_ENDPGM);
        let l_d = lower_table_cs(&lgkm_only);
        assert_eq!(
            l_d.barrier_modes,
            vec![9],
            "barrier preceded only by lgkmcnt with no vscnt/vmcnt since UAV store narrows to mode 9"
        );

        // (e) VICTORY_NARROW_BARRIER=0 preserves legacy mode 11 and alters host_settings/fingerprint.
        let hs_on = super::host_settings();
        let fp_on = super::super::translation_fingerprint();
        let prev = super::TEST_NARROW_BARRIER.replace(Some(false));
        let hs_off = super::host_settings();
        let fp_off = super::super::translation_fingerprint();
        let l_off = lower_table_cs(&lds_before_uav);
        super::TEST_NARROW_BARRIER.set(prev);
        assert_eq!(
            l_off.barrier_modes,
            vec![11],
            "VICTORY_NARROW_BARRIER=0 must preserve legacy mode 11"
        );
        assert_ne!(hs_on, hs_off, "VICTORY_NARROW_BARRIER must be reflected in host_settings()");
        assert_ne!(fp_on, fp_off, "VICTORY_NARROW_BARRIER must be reflected in translation_fingerprint()");
    }

    #[test]
    fn mesh_alloc_counts_forwards_gs_alloc_req() {
        // s_sendmsg sendmsg(MSG_GS_ALLOC_REQ): SOPP op=0x10, imm=9 -> 0xBF90_0009
        const S_SENDMSG_ALLOC: u32 = 0xBF90_0009;
        let position = super::SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        };
        let lower_ms = |words: &[u32], threads: u32| {
            let native = NativeProgram {
                stage: HwStage::Ms,
                wave64: false,
                vgprs: 10,
                layout: vec![root(RootType::Constants, 0, 0)],
                used: vec![],
                io: StageIo::Ms(crate::native::MeshIo {
                    outputs: vec![],
                    clip_cntl: 0,
                    threads,
                    max_vertices: 128,
                    max_primitives: 128,
                    topology: 2,
                    lds_bytes: 0,
                }),
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = ir::build(&native.code, false, native.vgprs).expect("mesh ir builds");
            let st = structure::structure(&p).expect("mesh structures");
            let res = resource::track(&p, &native.layout, native.stage, Some(&st))
                .expect("mesh resources");
            let io = io::raise(&p, &native).expect("mesh io");
            let mut l = lower(&Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: vec![],
                outputs: vec![position.clone()],
                prims: vec![],
                mesh_stride: 1,
            })
            .expect("mesh lowers");
            #[cfg(windows)]
            if let Ok(mut v) = super::super::validator::Validator::load(None) {
                v.validate(&mut l.dxil)
                    .expect("mesh DXIL must pass dxil.dll validation");
            }
            l
        };

        // 1) Unconditional entry-block MSG_GS_ALLOC_REQ from dynamic root constant s8 (user_data 0 in MS).
        let direct_ms = [
            0xBEFC_0308u32, // s_mov_b32 m0, s8
            S_SENDMSG_ALLOC,
            0x7E00_02F2,    // v_mov_b32 v0, 1.0
            0x7E02_0280,    // v_mov_b32 v1, 0
            0xF800_0941,
            0x0000_0001,    // exp prim v1, off, off, off done
            0xF800_08CF,
            0x0000_0000,    // exp pos0 v0, v0, v0, v0 done
            S_ENDPGM,
        ];
        let l_direct = lower_ms(&direct_ms, 128);
        assert!(
            l_direct.dynamic_mesh_counts,
            "entry-block MSG_GS_ALLOC_REQ must forward dynamic SetMeshOutputCounts"
        );

        // 2) Multi-wave (128 threads) wave-0 guarded MSG_GS_ALLOC_REQ diamond:
        //    s3 = MergedWaveInfo; if ((s3 >> 24) == 0) { m0 = s8; s_sendmsg(GS_ALLOC_REQ); }
        let wave0_ms = [
            0x9004_9803u32, // s_lshr_b32 s4, s3, 24
            0xBF06_8004,    // s_cmp_eq_u32 s4, 0
            0xBF84_0002,    // s_cbranch_scc0 +2 (skip m0 + sendmsg)
            0xBEFC_0308,    // s_mov_b32 m0, s8
            S_SENDMSG_ALLOC,
            0x7E00_02F2,    // v_mov_b32 v0, 1.0
            0x7E02_0280,    // v_mov_b32 v1, 0
            0xF800_0941,
            0x0000_0001,    // exp prim v1, off, off, off done
            0xF800_08CF,
            0x0000_0000,    // exp pos0 v0, v0, v0, v0 done
            S_ENDPGM,
        ];
        let l_wave0 = lower_ms(&wave0_ms, 128);
        assert!(
            l_wave0.dynamic_mesh_counts,
            "wave-0 guarded MSG_GS_ALLOC_REQ must hoist dynamic SetMeshOutputCounts to uniform dominator"
        );

        // 3) No MSG_GS_ALLOC_REQ -> safely falls back to static prologue.
        let no_alloc_ms = [
            0x7E00_02F2u32, // v_mov_b32 v0, 1.0
            0x7E02_0280,    // v_mov_b32 v1, 0
            0xF800_0941,
            0x0000_0001,    // exp prim v1, off, off, off done
            0xF800_08CF,
            0x0000_0000,    // exp pos0 v0, v0, v0, v0 done
            S_ENDPGM,
        ];
        let l_none = lower_ms(&no_alloc_ms, 128);
        assert!(
            !l_none.dynamic_mesh_counts,
            "mesh shader without MSG_GS_ALLOC_REQ must fall back to static counts"
        );

        // 4) VICTORY_MESH_ALLOC_COUNTS=0 disables dynamic counts and updates host_settings/fingerprint.
        let hs_on = super::host_settings();
        let fp_on = super::super::translation_fingerprint();
        let prev = super::TEST_MESH_ALLOC_COUNTS.replace(Some(false));
        let hs_off = super::host_settings();
        let fp_off = super::super::translation_fingerprint();
        let l_off = lower_ms(&direct_ms, 128);
        super::TEST_MESH_ALLOC_COUNTS.set(prev);
        assert!(
            !l_off.dynamic_mesh_counts,
            "VICTORY_MESH_ALLOC_COUNTS=0 must restore static SetMeshOutputCounts"
        );
        assert_ne!(
            hs_on, hs_off,
            "VICTORY_MESH_ALLOC_COUNTS must be reflected in host_settings()"
        );
        assert_ne!(
            fp_on, fp_off,
            "VICTORY_MESH_ALLOC_COUNTS must be reflected in translation_fingerprint()"
        );
    }

    #[test]
    fn fast_rcp_arcp_div_collapse_and_legacy_fmad() {
        let lower_cs = |words: &[u32]| {
            let mut l = lower_with(
                words,
                vec![root(RootType::ResourceHeap, 0, 0), root(RootType::Constants, 1, 1)],
                vec![],
            )
            .expect("fast_rcp CS lowers");
            #[cfg(windows)]
            if let Ok(mut v) = super::super::validator::Validator::load(None) {
                v.validate(&mut l.dxil)
                    .expect("fast_rcp DXIL must pass dxil.dll validation");
            }
            l
        };
        let pre: [u32; 6] = [
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null
            0xE034_1000,
            0x8002_0100, // buffer_load_dwordx2 v[1:2], v0, s[8:11], 0 offen
        ];
        let store_v1: [u32; 2] = [0xE070_1000, 0x8002_0100]; // buffer_store_dword v1, v0, s[8:11], 0 offen

        // 1) Plain v_rcp_f32 emits arcp and validates.
        let mut rcp_words = Vec::new();
        rcp_words.extend_from_slice(&pre);
        rcp_words.push(0x7E02_5501); // v_rcp_f32 v1, v1
        rcp_words.extend_from_slice(&store_v1);
        rcp_words.push(S_ENDPGM);
        let l_rcp = lower_cs(&rcp_words);
        assert_eq!(l_rcp.arcp_fdivs, 1, "plain v_rcp_f32 must emit fdiv arcp");

        // 2) Full v_div_scale..v_div_fixup collapses into strict IEEE fdiv (0 arcp).
        let mut div_words = Vec::new();
        div_words.extend_from_slice(&pre);
        div_words.extend_from_slice(&[
            0xD56D_6A03,
            0x0406_0502, // v_div_scale_f32 v3, vcc_lo, v2, v2, v1
            0xD56D_1008,
            0x0406_0501, // v_div_scale_f32 v8, s16, v1, v2, v1
            0x7E08_5503, // v_rcp_f32 v4, v3
            0xD54B_0005,
            0x23CA_0903, // v_fma_f32 v5, -v3, v4, 1.0
            0xD54B_0004,
            0x0412_0905, // v_fma_f32 v4, v5, v4, v4
            0x100A_0908, // v_mul_f32 v5, v8, v4
            0xD54B_0006,
            0x2422_0B03, // v_fma_f32 v6, -v3, v5, v8
            0xD56F_0004,
            0x0416_0906, // v_div_fmas_f32 v4, v6, v4, v5
            0xD55F_0001,
            0x0406_0504, // v_div_fixup_f32 v1, v4, v2, v1
        ]);
        div_words.extend_from_slice(&store_v1);
        div_words.push(S_ENDPGM);
        let l_div = lower_cs(&div_words);
        assert_eq!(l_div.arcp_fdivs, 0, "v_rcp_f32 fed by v_div_scale_f32 must stay strict IEEE");
        assert_eq!(
            l_div.collapsed_fdivs, 1,
            "IEEE v_div_scale..v_div_fixup idiom must collapse into a single strict fdiv"
        );

        // 3) v_mad_legacy_f32 uses rdna::LEGACY fast path (bounded collapses to single FMad,
        //    unbounded drops all 3x ftz() calls and differs from generic lowering).
        let mut mad_legacy_unbounded = Vec::new();
        mad_legacy_unbounded.extend_from_slice(&pre);
        mad_legacy_unbounded.extend_from_slice(&[0xD540_0001, 0x040A_0501]); // v_mad_legacy_f32 v1, v1, v2, v2
        mad_legacy_unbounded.extend_from_slice(&store_v1);
        mad_legacy_unbounded.push(S_ENDPGM);

        let mut mad_legacy_bounded = Vec::new();
        mad_legacy_bounded.extend_from_slice(&pre);
        // v_mad_legacy_f32 v1, v1, 2.0 (const 244 = 0xF4), v2 -> bounded finite non-zero factor
        mad_legacy_bounded.extend_from_slice(&[0xD540_0001, 0x0409_E901]);
        mad_legacy_bounded.extend_from_slice(&store_v1);
        mad_legacy_bounded.push(S_ENDPGM);

        let prev_rdna = super::TEST_RDNA.replace(Some(0));
        let l_mad_gen = lower_cs(&mad_legacy_unbounded);
        let l_mad_b_gen = lower_cs(&mad_legacy_bounded);
        super::TEST_RDNA.set(Some(super::super::rdna::ALL));
        let l_mad_rdna = lower_cs(&mad_legacy_unbounded);
        let l_mad_b_rdna = lower_cs(&mad_legacy_bounded);
        super::TEST_RDNA.set(prev_rdna);
        assert_ne!(
            l_mad_rdna.dxil, l_mad_gen.dxil,
            "v_mad_legacy_f32 under rdna::LEGACY must use the RDNA fast path"
        );
        assert!(
            l_mad_b_rdna.dxil.len() < l_mad_b_gen.dxil.len(),
            "bounded v_mad_legacy_f32 under rdna::LEGACY must collapse to a single FMad ({} vs {})",
            l_mad_b_rdna.dxil.len(),
            l_mad_b_gen.dxil.len()
        );

        // 4) VICTORY_FAST_RCP=0 disables arcp + collapse + legacy_fmad fast path and alters cache keys.
        let hs_on = super::host_settings();
        let fp_on = super::super::translation_fingerprint();
        let prev_rcp = super::TEST_FAST_RCP.replace(Some(false));
        let hs_off = super::host_settings();
        let fp_off = super::super::translation_fingerprint();
        let l_rcp_off = lower_cs(&rcp_words);
        let l_div_off = lower_cs(&div_words);
        super::TEST_FAST_RCP.set(prev_rcp);
        assert_eq!(l_rcp_off.arcp_fdivs, 0, "VICTORY_FAST_RCP=0 must disable arcp");
        assert_eq!(l_div_off.collapsed_fdivs, 0, "VICTORY_FAST_RCP=0 must disable div collapse");
        assert_ne!(hs_on, hs_off, "VICTORY_FAST_RCP must be reflected in host_settings()");
        assert_ne!(fp_on, fp_off, "VICTORY_FAST_RCP must be reflected in translation_fingerprint()");
    }

    #[test]
    fn rdna_opt_wave_base_lds_safe_bindless_and_mul_hi() {
        const S_BARRIER: u32 = 0xBF8A_0000;
        let validate = |dxil: &mut Vec<u8>| {
            #[cfg(windows)]
            if let Ok(mut v) = super::super::validator::Validator::load(None) {
                v.validate(dxil).expect("G6 DXIL must pass dxil.dll validation");
            }
        };

        // 1) AMD RDNA Wave32 wave_base kill: wave64 CS with group=64 and quad-confined ds_swizzle
        //    under host_rdna() != 0 + VICTORY_RDNA_WAVE32=1 allocates 0 LDS dwords (no wave_base
        //    LDS counter/barrier/atomic prologue), whereas VICTORY_RDNA_OPT=0 allocates 1 dword.
        let swizzle_cs = [
            0xD8D4_0000u32,
            0x0000_0000, // ds_swizzle_b32 v0, v0 offset:0
            S_ENDPGM,
        ];
        let lower_wave64_cs = |words: &[u32], threads: [u32; 3], lds_blocks: u32| {
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: true,
                vgprs: 8,
                layout: vec![root(RootType::Constants, 0, 0)],
                used: vec![],
                io: StageIo::Cs(ComputeIo {
                    // rsrc2: lds_size in bits 15..23 (in 128-dword = 512-byte blocks)
                    rsrc2: (lds_blocks << 15) | (1 << 1),
                    threads,
                }),
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = ir::build(&native.code, true, native.vgprs).expect("w64 ir");
            let st = structure::structure(&p).expect("w64 st");
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("w64 res");
            let io = io::raise(&p, &native).expect("w64 io");
            let mut l = lower(&Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: vec![],
                outputs: vec![],
                prims: vec![],
                mesh_stride: 0,
            })
            .expect("w64 lowers");
            validate(&mut l.dxil);
            l
        };

        let prev_rdna = super::TEST_RDNA.replace(Some(super::super::rdna::ALL));
        let prev_w32 = super::TEST_RDNA_WAVE32.replace(Some(1));
        let prev_maxw = super::TEST_HOST_WAVE.replace(Some(64));

        let l_wbase_on = lower_wave64_cs(&swizzle_cs, [64, 1, 1], 0);
        assert_eq!(l_wbase_on.wave_size, Some(32));
        assert_eq!(
            l_wbase_on.lds_dwords, 0,
            "RDNA Wave32 must not allocate wave_base LDS counter dword"
        );

        let prev_opt = super::TEST_RDNA_OPT.replace(Some(false));
        let l_wbase_off = lower_wave64_cs(&swizzle_cs, [64, 1, 1], 0);
        super::TEST_RDNA_OPT.set(prev_opt);
        assert_eq!(l_wbase_off.wave_size, Some(32));
        assert_eq!(
            l_wbase_off.lds_dwords, 1,
            "VICTORY_RDNA_OPT=0 must restore legacy 1-dword wave_base LDS counter"
        );

        // 2) Multi-wave (group=128) barrier-separated LDS shader gets Wave32 on RDNA,
        //    whereas unbarriered write->read LDS stays Wave64.
        let barrier_lds_cs = [
            0xD834_0000u32,
            0x0000_0100, // ds_write_b32 v0, v1
            S_BARRIER,
            0xD8D8_0000,
            0x0200_0000, // ds_read_b32 v2, v0
            S_ENDPGM,
        ];
        let unbarriered_lds_cs = [
            0xD834_0000u32,
            0x0000_0100, // ds_write_b32 v0, v1
            0xD8D8_0000,
            0x0200_0000, // ds_read_b32 v2, v0 (no s_barrier!)
            S_ENDPGM,
        ];
        let l_lds_safe = lower_wave64_cs(&barrier_lds_cs, [128, 1, 1], 1);
        assert_eq!(
            l_lds_safe.wave_size,
            Some(32),
            "barrier-separated multi-wave LDS shader must relax to RDNA Wave32"
        );
        let l_lds_unsafe = lower_wave64_cs(&unbarriered_lds_cs, [128, 1, 1], 1);
        assert_ne!(
            l_lds_unsafe.wave_size,
            Some(32),
            "unbarriered write->read LDS shader must NOT relax to Wave32"
        );

        super::TEST_HOST_WAVE.set(prev_maxw);
        super::TEST_RDNA_WAVE32.set(prev_w32);
        super::TEST_RDNA.set(prev_rdna);

        // 3) Bindless s_buffer_load_dwordx4 skips SLOT_STRIDES load + diamond when
        //    constants_raw() && raw_views() != 0, while still advertising SLOT_STRIDES
        //    in root_srvs for host heap_buffers() prep.
        let bindless_smem = [
            0xBE84_0300u32, // s_mov_b32 s4, s0 (ResourceHeap base)
            0xBE85_0380,    // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000,    // s_load_dwordx4 s[8:11], s[4:5], null
            0xF428_0304,
            0xFA00_0000,    // s_buffer_load_dwordx4 s[12:15], s[8:11], null
            0x7E00_020C,    // v_mov_b32 v0, s12
            0xD834_0000,
            0x0000_0000,    // ds_write_b32 v0, v0
            S_ENDPGM,
        ];
        let prev_raw = super::super::shader::RAW_VIEWS_HERE.replace(Some(1 << 20));
        let prev_cbv = super::super::shader::CONSTANTS_RAW_HERE.replace(Some(true));
        let mut l_bindless_on = lower_with(
            &bindless_smem,
            vec![root(RootType::ResourceHeap, 0, 0)],
            vec![],
        )
        .expect("bindless smem on lowers");
        validate(&mut l_bindless_on.dxil);
        assert_eq!(
            l_bindless_on.stride_loads, 0,
            "bindless s_buffer_load under PORT_CBV+raw_views must skip SLOT_STRIDES load"
        );
        assert!(
            l_bindless_on.root_srvs.contains(&super::super::shader::SLOT_STRIDES),
            "must still advertise SLOT_STRIDES in root_srvs so host syncs heap_buffers()"
        );
        let prev_opt2 = super::TEST_RDNA_OPT.replace(Some(false));
        let mut l_bindless_off = lower_with(
            &bindless_smem,
            vec![root(RootType::ResourceHeap, 0, 0)],
            vec![],
        )
        .expect("bindless smem off lowers");
        validate(&mut l_bindless_off.dxil);
        super::TEST_RDNA_OPT.set(prev_opt2);
        super::super::shader::CONSTANTS_RAW_HERE.set(prev_cbv);
        super::super::shader::RAW_VIEWS_HERE.set(prev_raw);
        assert_eq!(
            l_bindless_off.stride_loads, 1,
            "VICTORY_RDNA_OPT=0 must restore SLOT_STRIDES load"
        );

        // 4) mul_hi uses native dx.op.binaryWithTwoOuts.i32 (IMul/UMul) with NO SFI0::INT64 flag,
        //    and computes exact signed + unsigned high 32 bits on real GPU & WARP.
        let mul_hi_cs = [
            0xBE84_0300u32, // s_mov_b32 s4, s0
            0xBE85_0380,    // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000,    // s_load_dwordx4 s[8:11], s[4:5], null (SRV)
            0xF408_0302,
            0xFA00_0020,    // s_load_dwordx4 s[12:15], s[4:5], 0x20 (UAV)
            0x340E_0083,    // v_lshlrev_b32 v7, 3, v0
            0xE034_1000,
            0x8002_0107,    // buffer_load_dwordx2 v[1:2], v7, s[8:11], 0 offen
            0xD56A_0003,
            0x0002_0501,    // v_mul_hi_u32 v3, v1, v2
            0xD56C_0004,
            0x0002_0501,    // v_mul_hi_i32 v4, v1, v2
            0xE074_1000,
            0x8003_0307,    // buffer_store_dwordx2 v[3:4], v7, s[12:15], 0 offen
            S_ENDPGM,
        ];
        let layout_mul = vec![root(RootType::Table, 0, 0)];
        let used_mul = vec![
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 4,
                dwords: 4,
                user_data: 0,
                slot: 0,
            },
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 8,
                lower_bound: 0,
                stride: 4,
                dwords: 4,
                user_data: 0,
                slot: 0,
            },
        ];
        let lower_mul_cs = |words: &[u32]| {
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: false,
                vgprs: 8,
                layout: layout_mul.clone(),
                used: used_mul.clone(),
                io: StageIo::Cs(ComputeIo {
                    rsrc2: 1 << 1,
                    threads: [4, 1, 1],
                }),
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = ir::build(&native.code, false, native.vgprs).expect("mul ir");
            let st = structure::structure(&p).expect("mul st");
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("mul res");
            let io = io::raise(&p, &native).expect("mul io");
            let mut l = lower(&Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: vec![],
                outputs: vec![],
                prims: vec![],
                mesh_stride: 0,
            })
            .expect("mul lowers");
            validate(&mut l.dxil);
            l
        };
        let l_mul_on = lower_mul_cs(&mul_hi_cs);
        assert!(
            !l_mul_on.uses_int64,
            "native dx.op.binaryWithTwoOuts.i32 mul_hi must NOT set flags::INT64"
        );

        let hs_on = super::host_settings();
        let fp_on = super::super::translation_fingerprint();
        let prev_opt3 = super::TEST_RDNA_OPT.replace(Some(false));
        let hs_off = super::host_settings();
        let fp_off = super::super::translation_fingerprint();
        let l_mul_off = lower_mul_cs(&mul_hi_cs);
        super::TEST_RDNA_OPT.set(prev_opt3);
        assert!(
            l_mul_off.uses_int64,
            "VICTORY_RDNA_OPT=0 must restore i64 mul_hi emulation"
        );
        assert_ne!(hs_on, hs_off, "VICTORY_RDNA_OPT must be reflected in host_settings()");
        assert_ne!(fp_on, fp_off, "VICTORY_RDNA_OPT must be reflected in translation_fingerprint()");

        // Execute native mul_hi on hardware & WARP to verify high-word extraction (not low-word!).
        #[cfg(windows)]
        for warp in [false, true] {
            let Ok(host) = super::super::host::Host::new(warp) else {
                continue;
            };
            let cs = super::super::HostShader {
                stage: HwStage::Cs,
                dxil: l_mul_on.dxil.clone(),
                user_data: l_mul_on.user_data.clone(),
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: l_mul_on.root_cbvs.clone(),
                root_srvs: l_mul_on.root_srvs.clone(),
                root_uavs: l_mul_on.root_uavs.clone(),
                root_indexed_views: Vec::new(),
                half_views: l_mul_on.half_views.clone(),
            };
            let (root_sig, pso) = host.compute_pipeline(&cs).expect("mul_hi pso");
            let pairs: [(u32, u32); 4] = [
                (0x8000_0000, 4),          // u_hi = 2, i_hi = -2 (0xFFFF_FFFE)
                (0xFFFF_FFFE, 3),          // -2 * 3 = -6 -> u_hi = 2, i_hi = -1 (0xFFFF_FFFF)
                (0x0001_0000, 0x0001_0000),// 2^32 -> u_hi = 1, i_hi = 1
                (0xFFFF_FFFF, 0xFFFF_FFFF),// u_hi = 0xFFFF_FFFE, i_hi = 0
            ];
            let input_words: Vec<u32> = pairs.iter().flat_map(|&(a, b)| [a, b]).collect();
            let out = host
                .dispatch(
                    &root_sig,
                    &pso,
                    &super::super::host::Dispatch {
                        roots: vec![(0, super::super::host::Root::Constants(vec![0]))],
                        views: &[
                            super::super::host::View::Buffer {
                                data: &input_words,
                                stride: super::super::host::Stride::Raw,
                            },
                            super::super::host::View::RawUav(8),
                        ],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .expect("mul_hi dispatch");
            let tag = if warp { "warp" } else { "hardware" };
            for (idx, &(a, b)) in pairs.iter().enumerate() {
                let want_u = ((u64::from(a) * u64::from(b)) >> 32) as u32;
                let want_i = ((i64::from(a as i32) * i64::from(b as i32)) >> 32) as u32;
                assert_eq!(out[0][2 * idx], want_u, "{tag}: v_mul_hi_u32({a:#x}, {b:#x})");
                assert_eq!(out[0][2 * idx + 1], want_i, "{tag}: v_mul_hi_i32({a:#x}, {b:#x})");
            }
        }
    }

    #[test]
    fn legacy_mul_opt_and_plain_toggles() {
        let validate = |dxil: &mut Vec<u8>| {
            #[cfg(windows)]
            if let Ok(mut v) = super::super::validator::Validator::load(None) {
                v.validate(dxil).expect("N3 DXIL must pass dxil.dll validation");
            }
        };
        let prev_rdna = super::TEST_RDNA.replace(Some(super::super::rdna::ALL));
        let prev_opt = super::TEST_LEGACY_MUL_OPT.replace(Some(true));
        let prev_plain = super::TEST_LEGACY_MUL_PLAIN.replace(Some(false));

        // 1) host_settings()[4] bits 4 & 5 + translation_fingerprint() reflect both switches.
        let hs_default = super::host_settings();
        let fp_default = super::super::translation_fingerprint();
        assert_ne!(hs_default[4] & (1 << 4), 0, "VICTORY_LEGACY_MUL_OPT default bit 4 must be 1");
        assert_eq!(hs_default[4] & (1 << 5), 0, "VICTORY_LEGACY_MUL_PLAIN default bit 5 must be 0");

        super::TEST_LEGACY_MUL_OPT.set(Some(false));
        let hs_no_opt = super::host_settings();
        let fp_no_opt = super::super::translation_fingerprint();
        assert_eq!(hs_no_opt[4] & (1 << 4), 0);
        assert_ne!(hs_default, hs_no_opt);
        assert_ne!(fp_default, fp_no_opt);

        super::TEST_LEGACY_MUL_OPT.set(Some(true));
        super::TEST_LEGACY_MUL_PLAIN.set(Some(true));
        let hs_plain = super::host_settings();
        let fp_plain = super::super::translation_fingerprint();
        assert_ne!(hs_plain[4] & (1 << 5), 0);
        assert_ne!(hs_default, hs_plain);
        assert_ne!(fp_default, fp_plain);

        // 2) Exact OPT=1 elides legacy_mul guard on norm_quotient (tbuffer 16_UNORM) outputs,
        //    and PLAIN=1 elides legacy_mul guard on unbounded raw buffer inputs.
        // Shader A: two 16_UNORM tbuffer loads multiplied by v_mul_legacy_f32.
        let norm_mul_cs = [
            0xBE84_0300u32, // s_mov_b32 s4, s0
            0xBE85_0380,    // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000,    // s_load_dwordx4 s[8:11], s[4:5], null (SRV)
            0xF408_0302,
            0xFA00_0020,    // s_load_dwordx4 s[12:15], s[4:5], 0x20 (UAV)
            0xE838_0000,
            0x8002_0100,    // tbuffer_load_format_x v1, v0, s[8:11], 0 format:7 (16_UNORM)
            0xE838_0004,
            0x8002_0200,    // tbuffer_load_format_x v2, v0, s[8:11], 0 offset:4 format:7 (16_UNORM)
            0x0E02_0501,    // v_mul_legacy_f32 v1, v1, v2
            0xE070_0000,
            0x8003_0100,    // buffer_store_dword v1, v0, s[12:15], 0
            S_ENDPGM,
        ];
        // Shader B: two unbounded raw buffer loads multiplied by v_mul_legacy_f32.
        let raw_mul_cs = [
            0xBE84_0300u32, // s_mov_b32 s4, s0
            0xBE85_0380,    // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000,    // s_load_dwordx4 s[8:11], s[4:5], null (SRV)
            0xF408_0302,
            0xFA00_0020,    // s_load_dwordx4 s[12:15], s[4:5], 0x20 (UAV)
            0xE034_0000,
            0x8002_0100,    // buffer_load_dwordx2 v[1:2], v0, s[8:11], 0
            0x0E02_0501,    // v_mul_legacy_f32 v1, v1, v2
            0xE070_0000,
            0x8003_0100,    // buffer_store_dword v1, v0, s[12:15], 0
            S_ENDPGM,
        ];
        let layout = vec![root(RootType::Table, 0, 0)];
        let used = vec![
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 4,
                dwords: 4,
                user_data: 0,
                slot: 0,
            },
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 8,
                lower_bound: 0,
                stride: 4,
                dwords: 4,
                user_data: 0,
                slot: 0,
            },
        ];
        let compile = |words: &[u32]| {
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: false,
                vgprs: 8,
                layout: layout.clone(),
                used: used.clone(),
                io: StageIo::Cs(ComputeIo {
                    rsrc2: 1 << 1,
                    threads: [1, 1, 1],
                }),
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = ir::build(&native.code, false, native.vgprs).expect("ir");
            let st = structure::structure(&p).expect("st");
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("res");
            let io = io::raise(&p, &native).expect("io");
            let mut l = lower(&Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: vec![],
                outputs: vec![],
                prims: vec![],
                mesh_stride: 0,
            })
            .expect("lower");
            validate(&mut l.dxil);
            l
        };

        super::TEST_LEGACY_MUL_PLAIN.set(Some(false));
        super::TEST_LEGACY_MUL_OPT.set(Some(true));
        let norm_opt_on = compile(&norm_mul_cs);
        super::TEST_LEGACY_MUL_OPT.set(Some(false));
        let norm_opt_off = compile(&norm_mul_cs);
        assert!(
            norm_opt_on.dxil.len() < norm_opt_off.dxil.len(),
            "VICTORY_LEGACY_MUL_OPT=1 must shrink norm_quotient legacy_mul ({} vs {})",
            norm_opt_on.dxil.len(),
            norm_opt_off.dxil.len(),
        );

        super::TEST_LEGACY_MUL_OPT.set(Some(true));
        super::TEST_LEGACY_MUL_PLAIN.set(Some(false));
        let raw_guarded = compile(&raw_mul_cs);
        super::TEST_LEGACY_MUL_PLAIN.set(Some(true));
        let raw_plain = compile(&raw_mul_cs);
        assert!(
            raw_plain.dxil.len() < raw_guarded.dxil.len(),
            "VICTORY_LEGACY_MUL_PLAIN=1 must drop the 5-op guard ({} vs {})",
            raw_plain.dxil.len(),
            raw_guarded.dxil.len(),
        );

        super::TEST_LEGACY_MUL_PLAIN.set(prev_plain);
        super::TEST_LEGACY_MUL_OPT.set(prev_opt);
        super::TEST_RDNA.set(prev_rdna);
    }
