//! Frozen wire-compatibility repair vectors captured from untouched `srs 0.3.0` (`X7`).
//!
//! Never edit a fixture vector to make a migration pass. Any byte mismatch
//! means the wire format diverged.

use streaming_rs::codec::{BatchDecoder, BatchEncoder, IncrementalEncoder};
use streaming_rs::decode::batch_decoder;
use streaming_rs::encode::{batch_encoder, incremental_encoder};
use streaming_rs::profile::{
    Engine, Field, Gf8Engine, Gf16Engine, Profile, recommended_gf8_engine, recommended_gf16_engine,
};

fn sample_data(k: usize, symbol_len: usize, seed: u64) -> Vec<u8> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ seed.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (0..k * symbol_len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u8
        })
        .collect()
}

fn to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use core::fmt::Write;
        write!(&mut s, "{b:02x}").unwrap();
    }
    s
}

fn encode_repairs(engine: Engine, k: usize, m: usize, symbol_len: usize, seed: u64) -> Vec<u8> {
    let profile = Profile::resolve(engine, k, m, symbol_len).unwrap();
    let data = sample_data(k, symbol_len, seed);
    let mut repairs = vec![0u8; m * symbol_len];
    if let Ok(enc) = batch_encoder(&profile) {
        let mut scratch = enc.scratch();
        enc.encode_into_with(&data, &mut repairs, &mut scratch)
            .unwrap();
        if let Ok(mut inc) = incremental_encoder(&profile) {
            for i in 0..k {
                inc.feed(i, &data[i * symbol_len..(i + 1) * symbol_len])
                    .unwrap();
            }
            for j in 0..m {
                assert_eq!(
                    inc.repair(j).unwrap(),
                    &repairs[j * symbol_len..(j + 1) * symbol_len],
                    "{engine:?} incremental vs batch mismatch at k={k} m={m} s={symbol_len}"
                );
            }
        }
    } else {
        let mut inc = incremental_encoder(&profile).unwrap();
        for i in 0..k {
            inc.feed(i, &data[i * symbol_len..(i + 1) * symbol_len])
                .unwrap();
        }
        for j in 0..m {
            repairs[j * symbol_len..(j + 1) * symbol_len].copy_from_slice(inc.repair(j).unwrap());
        }
    }
    repairs
}

/// `(engine, k, m, symbol_len, seed, expected_hex_repairs)` captured from `srs 0.3.0`.
const FIXTURES: &[(Engine, usize, usize, usize, u64, &str)] = &[
    (
        Engine::StandardCauchy,
        5,
        3,
        7,
        1,
        "58f47c0b4c3caa0d2845d314fb8f69e5a7f821a031",
    ),
    (
        Engine::StandardCauchy,
        11,
        4,
        63,
        2,
        "94b11d1f5d7cb6cfc720d76a67496d842100fab5db3e90b8e1923beb974318dab136352df9295de0a297112ef8de6142ff7ba994fa9ce04dd07c48c85630f65242de36164afb6592bafc242107adb74708694fc59ab5aa717d609f94789f9debd9908fe30291614a4541f46ae8ea3b00307a0c5f0496ecc05347e763605a3b7ab6aca22176c6d34d84c4edbeb52a0b31d364d7a1a247f1dd5b83736460b9aed4542bc5a467a9f23286950118e6f7589b3852a344a2758a237d4924e4241fa82df305e97859d8d9578c910a0caa3293550efc41565eadc794d9dc0d01b14cdfb724f265816de3c59b3b90e1b2d714426a1a6ede6c3b54c55bd3445688",
    ),
    (
        Engine::StandardCauchy,
        37,
        7,
        17,
        3,
        "e31109dca19635a9e42b2f72794f9731a46bbc1af00633c4125c3829c5d5dc7421aa1a2e381812a3dfc2a58e5fe7788ae30d499e408f9e73024f6fda87e0f07a94641e0b5ae9fc908afc6f626e68e624694a3c16fb2c6d3e36634974aaace44900ade4a2ac90f577bd0f9dcc00b0a2824fdb10e6aef428",
    ),
    (
        Engine::StandardCauchy,
        12,
        4,
        7,
        4,
        "38eb999f00fa7c4c1dd7ea07f29fab960d23bd5418f1b036f621d254",
    ),
    (
        Engine::StandardCauchy,
        13,
        4,
        7,
        5,
        "16d8235fcfbf86876cca73936d96632d5fdf813bf99dc96ee2298713",
    ),
    (
        Engine::StandardCauchy,
        64,
        32,
        7,
        6,
        "55d8b698d8a77e7a3acdb5af234160db08a1e916fbcee21b6efdb8440750efb7b12335eea745a2c8bb503864146b340bac23524fd2e73c07b8bfeb306820113eb5bd181dd02abd8ad529eba1585c49e4134537de05c50a8dc912d26bd27bdb59b5495000196c4fa533a0528560e3fcca3815a70894c6393e43d98d44a5288128776960b6ddef6d56e1b2ca6751ec74bbdc54fb60eb1e15ff3fe5f16d5d673b167d39597bb396b53e16024eb8ff671724df3c01144381929a3b1a3dcb3da3de3a3b83136ad9d9bd07f988609d47dea5bb979a02930d2e655c2ace664a57f8a307",
    ),
    (
        Engine::StandardCauchy,
        250,
        5,
        7,
        7,
        "05c3dcbf14e0a560351de600a4af4732f3a150269ea86c6132085623965eefcc395783",
    ),
    (
        Engine::StandardCauchy,
        250,
        6,
        7,
        8,
        "1a3c5c8a8de042ae396d9cda4ec445bf5192489920467843d94727b9c2d9e26eb06bb54933d9695974e3",
    ),
    (Engine::StandardCauchy, 255, 1, 7, 9, "5367e0f76a04e8"),
    (
        Engine::StandardCauchy,
        10,
        4,
        64,
        10,
        "08841474489d7d85a79eb5bbc516a6315ff099d785b0d9fe07baffc948929afa53b096cecbf96e6aca25e53f21b0ac68034819695add57249f69a35cc11d0a2facfa705e9b5ff449bb5f8779d16c32510f14cbf11189d50c47c8113d094f1f873c15c3c9f1e168679c2a809ee603082072a101f744f31a7eac5ba08738cea21f5ea1d19f6ad831496d79561579e86106c516bf04dd494bc31997297bb529567b5a16630d9387f90db11ec60b5ee42c816687d46b6b38401e2692acdd380748738213f7a9acf57e87da81967135ab1250caf936e9d0954133208d66e73b49961ada5f2dcf2e6b63559ca688c22a371b22a6aac498f675ba87f860c480044fbccd",
    ),
    (
        Engine::GoodCauchy,
        5,
        3,
        7,
        1,
        "939fcb46d08aee8455ba709150e9369581b6bea9ad",
    ),
    (
        Engine::GoodCauchy,
        11,
        4,
        63,
        2,
        "25fb8740f7073a17a25db76ce5b3bb52fdcab0fbd2f5f1765591dcc04cf7edc9abc092e7e2f4a276f1e86bbc6cafe358a6601c368532a878114aab303ae782c9b2bfd3b6faf09a01923db9a1e06dc3f7f1012c18c5680c5581df058cff844cb69a16839c7727f2b8a5f3eeafab33603ca0dcbc1d8327c1f50d9560518f5b18a0760f73b036ae2ccd4d7ff97787b619d32ca0a74aac4806661e1d2073c3a2105e7586cde79bd2a64e8905f97235301f8cc4d1f7814965a3931a5eda00f40ada57ec5756957d672869c58a73c0e74cd423ead1948480679bcd59ae8095b0c2510affbfc784926552170144fa4026073b16998e1558317e2bd06d1f5789",
    ),
    (
        Engine::GoodCauchy,
        37,
        7,
        17,
        3,
        "ff921f0b3fd27e7dd8c7bbc78e51587d12eba97bc2427fd0276df1520f13c6a3ce3257ab703ef984d4658dbe3b5325b8ab6c4ac87b9bfaf3e03109566317938890edb528721b8a09157f386cc117836616c033d8e0dbdec506f7983bd3631b28171ba9dc33ff634f7ef600ef14df15abb73e3628a80594",
    ),
    (
        Engine::GoodCauchy,
        12,
        4,
        7,
        4,
        "b9114531844ca0782f33698f0e11bdc7e2a220f3ba77376b5ffbdee2",
    ),
    (
        Engine::GoodCauchy,
        13,
        4,
        7,
        5,
        "eeede1984c7ce6b2a6983d2253ad5fbd1b4138e4b7be14668098f4cd",
    ),
    (
        Engine::GoodCauchy,
        64,
        32,
        7,
        6,
        "adab612335cc71d30eda1905d318907bfec0bf44ab54141565fe16f66d5c95053f270aca3af685c7dff9b008b279fc95e5dc078c89a2bb6db55d7ecb5f39c0d901b5fcd36bc62072bb223e70ede1035614ac930629d73f790a3e2bc25eec86bc0a1d4e3b2a1350bf34e18c7cc8118b9233db4a7abe2a239d08e0e25c81d666e318dd5d4663caed897a4ff4d8329bf279b8b0cee7a770cce7b4838412fa7892142ebc98f9bdaf66080c3336ae17991df30036b4ffa23f78be82858347fad26e6b964e5aa52919e44f63f930f0845442f83610d836bcb6b7a0472e244fad5dfb45",
    ),
    (
        Engine::GoodCauchy,
        250,
        5,
        7,
        7,
        "ebe6c70c7d2b0cf49eef73375d120ffd0361a98d44930dad7acf480261e093442e2452",
    ),
    (
        Engine::GoodCauchy,
        10,
        4,
        64,
        10,
        "595ccd8c89424193ec7fb07d7ad98e375b5469b17263f21abb898151f7c2441319d37dcdaa27f5c42dc0e00fc752ed65903bf17314593aea8c8aef324afb273cb607d2ca38517ab48e2b2ecfbce1668fa493d0283f5f110cb193a833cf0213ccc01b04f208af7e1d4f1df2a9b22bfbe3cc39efdc5e3ff534aa9d7e4935543dc1115770574396bad4d22314282bbb4063f877ee77a808d6057149857c5f05d2af411cb2d16edbe49569159f89cd96a4486f39305865b48837adc137b17ffeee56758f605ad4c18d70ac9a512f24d7482ac6599af193379f0faed8fc7f5c7af483e146e029aa8219a36a444f59911081be5b5eeec2d1e233cadc8b05540e433f86",
    ),
    (
        Engine::Gf8Afft,
        5,
        3,
        7,
        1,
        "d476c313ba1fb6ebeb459e0413543d75a3992a4c61",
    ),
    (
        Engine::Gf8Afft,
        11,
        4,
        63,
        2,
        "5e05d49a38c1ffe1003b7eef06cee85b581bb8d4447d81a5dfdd7b016148c888acc11edaee6d2acf5569a47d869b3304daa9aad1b210edb16aa87dcbd29348f4d29476c228ba0e3e4d05225665dd260a09b814750e583bb8cab6c2e71971cf3aefd98bbe736dc63c56092c4ae1b0e993d16312a5a92f52a800bf396cf2dbfb8662919a5840efa66172ac6902a92425de4d4878d6d38bc400aa5fc8c46babd1a45b15a3339557e8ba168ad5181ada0037f656bac055f55921969051dd65782570b0c45a612c8dff5d8caeb328e0e82abab6c6cfdeb636960b41d629f8afe51383c91506fe766dc1f23c8e0242f12bf931c77cc2e80f338e0dc74fe1ed",
    ),
    (
        Engine::Gf8Afft,
        37,
        7,
        17,
        3,
        "e7d34942d749cdf91b27def1c1819e9068fb1ef206417dcff6db4544dd16596ee30eaa6981dc514286f40fd94639b89096980ccf53b259f8d43344bfc6ca020d5b0df5937efb9dc33db7fe7a468d8f0e9799766c6bb98c9a67b48bd3c5ad793ca35b132692da7e37cc9fea7858fe2c4428b00017a7358b",
    ),
    (
        Engine::Gf8Afft,
        12,
        4,
        7,
        4,
        "869b2c04989cacab0eac0707f4b820e68eda4fadf9d81ec58e46a218",
    ),
    (
        Engine::Gf8Afft,
        13,
        4,
        7,
        5,
        "be7a0dbddf5d7f3e311f266d6f9228c3b994b830d11999ffa0df2eac",
    ),
    (
        Engine::Gf8Afft,
        64,
        32,
        7,
        6,
        "6c2e2a782e369cbaec14bd7abcd27db94c0319ad9283c24304a75370b1ce2cae9bbc11a836f494b6c4ceff5bbea695dbedbcddab7160d9b153e20ab3312b1ccabdf1d4766274f1f3c0e30a0382a49ef70ff4021ba2585f42328b71a6713eb906bd9ece005017ab252487dd0e7d4623a5ff3a364c12cf7bcac1aa42702567286754b57d2a8c2c93fb550ca5cc4abbc3c408e8927d0ae13ab44e73cd9320cc68ad0b7b063e8801bdcaad132f53b4cc290d9fd984bec128276b68c75d215d101bec683b0f22aaaaf1b181e07ddae71b25c4856b13a3ee52dfa4748348097f0510b1",
    ),
    (
        Engine::Gf8Afft,
        250,
        5,
        7,
        7,
        "6fa85fbb61b5de68ec85cae16b0689d9a47379d79b48112c2bf98463437564af103b8e",
    ),
    (
        Engine::Gf8Afft,
        250,
        6,
        7,
        8,
        "2954cf3b20d16c0b55d043b010ebdd1c1a0138051e85cb5f1e96660fe74510d35aa968325914f60e3933",
    ),
    (Engine::Gf8Afft, 255, 1, 7, 9, "0925a8cddeeff8"),
    (
        Engine::Gf8Afft,
        10,
        4,
        64,
        10,
        "0664fac9248d91f98b50d8d3049c0597f2f658b3254810135a0ecc32c90326743c047e01964c5f8ab7f25504ac5edfa2848fbacc7295e640eac1b79cbec5dd5de435c9ddbbcda614d2229f05f61cdc62292cb4e599801e6a29c424bd37a44f53eef4f0d12595e33fd22a41423305f39918eca06fa27febedfd1e7b658c9f9fa1fc7d8305235c4a1a4506e2041cf89700885f08c54d5af8151f5db2a54a5b9c73a73f8ebc0d97c3566b15b2b3fafa35a42971f1179b49476af6f4345a2a8602edeecdf4f0a29766a51ec5acbf4e32c162cc9fd0a0e2fbc63862852c0c9ce8fe6533fbd50faf44e37d6ab6b292412a17809fdd305f2a96d0baebccbe2bf32ed8e5",
    ),
    (
        Engine::Tower,
        5,
        3,
        6,
        101,
        "a7dc04e400f8ea4ba748684982fe0a02684d",
    ),
    (
        Engine::Tower,
        11,
        4,
        64,
        102,
        "dd8b6feb0b36ca36790cf22f63f0ccad487a0be6fed1f311bfb501401baa3a979aab05a2573b276723d4d12a1d952df591a17f349143823137894a6ae08d3facf748df1570b9559604b876b0ccdeeb073a18f92b85cf0aa4e9a9dd19a19e430d8e283945ae5d7d0d696c3585d171aaf84a6bcb34a04a59afa6df750eb1d258f8a3e9865e87e98f1f10168e1c476e2a3fede06197e472e8f1611ee120a058b342b96b393781bf37ba10f645ab9e8cf40d1b859ac77d33d14f0a843b7fed3b3c1d893d35bffef6bd4460f41d331df08b8763c388104e228ff3355bab26eabe273b8112657307198a8d1434081817d006c425dafe284cedc20a42b60154848d68c3",
    ),
    (
        Engine::Tower,
        37,
        7,
        18,
        103,
        "27cec0874756a97b6f6765593598bf167b1639e8345af64c583332673f7fc91e621d94d7bf942e755237dbc1c17ffaac5b31323ea354e175df852348139986b675b505f9f69e51738a247f34aaf48a8e8506758d3afac9cceb43edc4dd5ad92219c4057fb4091c47360a4a272ffb62df4a9387c1bc0276258aff5c1ce95c",
    ),
    (
        Engine::Tower,
        32,
        4,
        6,
        104,
        "b305f9822046bba98db86f708ead477112b226ab28a1d95c",
    ),
    (
        Engine::Tower,
        12,
        4,
        6,
        105,
        "a39f9c61f6a55cfb12025963d7656f8f6abe04ae05a10fc9",
    ),
    (
        Engine::Tower,
        13,
        4,
        6,
        106,
        "e230dfdd31a4d68740d757f7e5a6090b2ac5e39f2f159ed9",
    ),
    (
        Engine::Tower,
        64,
        32,
        6,
        107,
        "01af4b446fcbe1411513ca89e9b686b3e6b2699b15507e0ade7a71daba3398ed0227e732d6c9a263dbbbf182d5061688b9b6e475ff10940899c2c8bf661ef5300d6344ba00fde637ef6b806ea0fefe6057fa0d91777252f990408fa59e19cffc66ddda1274558427312098264ce8f600b637b6081d2ef7e7f27c42023a610d5c81e2ae8b3917a78cefd3270544075a31854da7d82df07b3e34af41519f329edfde8673feb3e02794a8ae8bf05b056b912fe43c14318d2f02571da9a03f506fc5",
    ),
    (
        Engine::Tower,
        250,
        6,
        6,
        108,
        "018edb3dce75a9c0682f42f63d129f834e64a8d49303eeeb5be528cf8835307e348b9e8e",
    ),
    (Engine::Tower, 255, 1, 6, 109, "6aeaa651961e"),
    (Engine::Tower, 255, 2, 6, 110, "4b53645f20e36a8a20d2acf3"),
    (
        Engine::Tower,
        255,
        2,
        64,
        111,
        "67514e5dfb4d8d6ed44a7cf357f4231fd12ac8422d5cd8fc80e3dc3f2f3272f2aa87aacb076b9e7c2963e520e56efb9e68b23325db7a973c49f5cc932d74e4b2a58dfa5f74f8bf2b4b41474c73d77a6588b4223c653be66bc889678e4c13f4cb13aa2719412ace190891603b760064b8b670efce21294ea33ea49ae4d2c42ef0",
    ),
    (
        Engine::Gf16Afft,
        5,
        3,
        6,
        101,
        "d46f185682b71b941321e1f5cf309f2354ea",
    ),
    (
        Engine::Gf16Afft,
        11,
        4,
        64,
        102,
        "25099b775e3f0025adeec12ac9b2652321467dc643d3339ebb4f4dc446b90ef8c47ffa16b03cc95f72e8770003432a283c220270c2c5bcc2bf5f3c3c0c4681fb92e5864091da2670c2bb489d867fc18f6af7639bc9ba18e1b84b6c5b2140cd96feb65e1c4b9257dabc7024b3aa6b398439d5cb3d04d751edec3159caa42a5a36ac39da0adcb7b33b95483db1ec36af06645c0588c1b712293d7cab80ed94dc15701a49d6ea1c426fdf21928e7f63e88e1c4d494187e7b71c53108ffa125a18db1688777a957a3ea4c31256787a7596ef24c5c47452d00be550d876f26313585223e9db734587bded6ed1c8e8f42c9a0db352140d84319baa86b9e0092a624162",
    ),
    (
        Engine::Gf16Afft,
        37,
        7,
        18,
        103,
        "86c890f31f9e472939be4b5836a7874583827abdde2bc7cf0a00acba14263bf8461f5da1f460705257a6a63595dbdb8098977d85428b4e71686dc26a8c87055b499fb9df8954d52c71abce88fc47504f60e492f3e444ae5d384d8be6b5ce0c907139f90f0bd4cf8e13f7910a98f36495a4b91ec8ba90f32ec6d71c39908c",
    ),
    (
        Engine::Gf16Afft,
        32,
        4,
        6,
        104,
        "8a7be7a22211f3ce91676585ab8abf73f341359301757140",
    ),
    (
        Engine::Gf16Afft,
        12,
        4,
        6,
        105,
        "ff03aec14923bddce5633f242066f3e4ba6c979f0935201c",
    ),
    (
        Engine::Gf16Afft,
        13,
        4,
        6,
        106,
        "a1763e83c9c3289ba8ca19e67ac5986f121bcd07fa17cc25",
    ),
    (
        Engine::Gf16Afft,
        64,
        32,
        6,
        107,
        "474660b7a2b311e0878b0481afe83ae7d9ebff640784a63402669c4733c2177467e960760745fd464f20993a9112ad92dd9488813327a66b56529cf0b4d691d171b2a56fe0ae0d5fda1e76595f680ddc1268fb66cbd03a7323800642dee4dda88b5cea66d7580e3f35c02a1b7cdde5071346d6406f34603ab4f26664f752206fc65e5ed64939eaaa654cc3abcf35d11f1d732a56b4b2d5c1aaf76c7386520ff56c05d54ac16f2756e257d581d5807e16aac7c30648238768303219c8efaac108",
    ),
    (
        Engine::Gf16Afft,
        250,
        6,
        6,
        108,
        "a630df31e20ab649d49b579f5610e4ad34d075c9b3a9738a9f1913815e58255896f32460",
    ),
    (Engine::Gf16Afft, 255, 1, 6, 109, "a65c57b2687d"),
    (Engine::Gf16Afft, 255, 2, 6, 110, "4b0e208ba4630c9023999889"),
    (
        Engine::Gf16Afft,
        255,
        2,
        64,
        111,
        "2fe5d9689fc57a04526f2d10351671b9385e776daa4c04215612af848e4e0aa94e5ec2fef768e6f5afd63cbeeeda14e06dcd43a59eb36ec9e233fd360a20f6878b31c37fc499d6dd766e0185ff7c897e84e2a375b2b43b5c64d053a8d88086c8549c2c75a72410b2a146940c9157a0bb72caffaad31e7f919645ad9078995161",
    ),
];

#[test]
fn all_five_engines_match_srs_0_3_0_wire_bytes_bit_for_bit() {
    assert_eq!(FIXTURES.len(), 50);
    for &(engine, k, m, symbol_len, seed, expected_hex) in FIXTURES {
        let repairs = encode_repairs(engine, k, m, symbol_len, seed);
        assert_eq!(
            to_hex(&repairs),
            expected_hex,
            "WIRE MISMATCH for {engine:?} k={k} m={m} symbol_len={symbol_len} seed={seed}"
        );

        let profile = Profile::resolve(engine, k, m, symbol_len).unwrap();
        let data = sample_data(k, symbol_len, seed);
        let erase = m.min(k);
        let received: Vec<(usize, &[u8])> = (erase..k)
            .map(|i| (i, &data[i * symbol_len..(i + 1) * symbol_len]))
            .chain((0..erase).map(|j| (k + j, &repairs[j * symbol_len..(j + 1) * symbol_len])))
            .collect();
        let mut dec = batch_decoder(&profile).unwrap();
        let mut out = vec![0u8; k * symbol_len];
        dec.decode_into(&received, &mut out).unwrap();
        assert_eq!(
            out, data,
            "DECODE MISMATCH for {engine:?} k={k} m={m} symbol_len={symbol_len}"
        );
    }
}

#[test]
fn profile_recommended_boundary_matrix_matches_srs_0_3_0() {
    // 255/1
    assert_eq!(recommended_gf8_engine(255, 1), Gf8Engine::StandardCauchy);
    assert_eq!(recommended_gf16_engine(255, 1), Gf16Engine::Tower);
    assert_eq!(
        Profile::recommended(Field::Gf256, 255, 1, 7)
            .unwrap()
            .engine(),
        Engine::StandardCauchy
    );
    assert_eq!(
        Profile::recommended(Field::Gf65536, 255, 1, 6)
            .unwrap()
            .engine(),
        Engine::Tower
    );

    // 255/2
    assert!(Profile::recommended(Field::Gf256, 255, 2, 7).is_err());
    assert_eq!(recommended_gf16_engine(255, 2), Gf16Engine::Afft);
    assert_eq!(
        Profile::recommended(Field::Gf65536, 255, 2, 6)
            .unwrap()
            .engine(),
        Engine::Gf16Afft
    );

    // 12/4 (3 * 4 == 12 -> GF16 Afft)
    assert_eq!(recommended_gf8_engine(12, 4), Gf8Engine::GoodCauchy);
    assert_eq!(recommended_gf16_engine(12, 4), Gf16Engine::Afft);

    // 13/4 (3 * 4 == 12 < 13 -> GF16 Tower)
    assert_eq!(recommended_gf8_engine(13, 4), Gf8Engine::GoodCauchy);
    assert_eq!(recommended_gf16_engine(13, 4), Gf16Engine::Tower);

    // 250/6 (256 > 255 -> GF8 StandardCauchy; 256 <= 256 and 18 < 250 -> GF16 Tower)
    assert_eq!(recommended_gf8_engine(250, 6), Gf8Engine::StandardCauchy);
    assert_eq!(recommended_gf16_engine(250, 6), Gf16Engine::Tower);

    // 64/32 (GF8 GoodCauchy, never Afft; GF16 Afft)
    assert_eq!(recommended_gf8_engine(64, 32), Gf8Engine::GoodCauchy);
    assert_eq!(recommended_gf16_engine(64, 32), Gf16Engine::Afft);
}
