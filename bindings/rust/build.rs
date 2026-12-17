fn main() {
    if let Ok(dir) = std::env::var("JAIKOOO_LIB_DIR") {
        println!("cargo:rustc-link-search=native={dir}");
    } else {
        println!("cargo:rustc-link-search=native=../../build");
        println!("cargo:rustc-link-search=native=/usr/local/lib");
        println!("cargo:rustc-link-search=native=/usr/lib");
    }
    println!("cargo:rustc-link-lib=dylib=jaikooo");
    println!("cargo:rerun-if-env-changed=JAIKOOO_LIB_DIR");
}
