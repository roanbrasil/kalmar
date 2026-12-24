use kalmar_tensor::{autograd::Tape, nn::*, seq2seq::*, Tensor};
#[test]
fn translate() {
    let mut p = Params::new(42);
    let model = Model::new(&mut p, 10, 6, 16, 2).unwrap();
    let mut opt = Optimizer::Adam(Adam::new(p.numel(), 0.01));
    let pairs = [
        ([2, 3, 4, 1], [0, 6, 7, 8, 1]),
        ([2, 3, 5, 1], [0, 6, 7, 9, 1]),
    ];
    let trace = model.inspect(&p, &pairs[0].0, &[0, 6]).unwrap();
    assert_eq!(trace.cross.weights(0).unwrap().shape(), [2, 4]);
    assert_eq!(trace.decoder.weights(0).unwrap().data()[1], 0.);
    assert_eq!(
        &trace.logits.data()[..10],
        model.inspect(&p, &pairs[0].0, &[0]).unwrap().logits.data()
    );
    for i in 0..120 {
        let (x, y) = pairs[i % 2];
        let loss = model.train(&mut p, &mut opt, &x, &y).unwrap();
        if i % 20 == 0 {
            println!("{i} {loss}")
        }
    }
    for (x, y) in pairs {
        assert_eq!(model.generate(&p, &x, 0, 1).unwrap(), y);
    }
}
#[test]
fn cross_gradient() {
    let q = Tensor::from_vec(vec![1, 2], vec![1., -1.]).unwrap();
    let k = Tensor::from_vec(vec![2, 2], vec![2., 0., 0., 1.]).unwrap();
    let mut t = Tape::new();
    let a = t.var(q);
    let b = t.var(k);
    let y = t.attend(a, b, b, 1).unwrap();
    let l = t.sum(y);
    let g = t.backward(l).unwrap();
    let p = 1. / (1. + (-3. / 2f64.sqrt()).exp());
    let ds = p * (1. - p) / 2f64.sqrt();
    assert!((g.get(a).unwrap().data()[0] - 2. * ds).abs() < 1e-10);
    assert!((g.get(b).unwrap().data()[0] - p - ds).abs() < 1e-10);
}
